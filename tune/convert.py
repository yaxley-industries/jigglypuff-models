"""Converts the Tune Studio singing aligner to Core ML with 8-bit weights.

Usage: python tune/convert.py OUT_DIR

Source: tuneperfect/tunestudio-aligner (CC BY-NC 4.0), an ONNX export of MahmoudAshraf/mms-300m-1130-forced-aligner
(Meta MMS-300M wav2vec2, CC BY-NC 4.0) fine-tuned on sung lyrics. Its weights are mapped back into transformers'
Wav2Vec2ForCTC (checked against ONNX Runtime), wrapped to return log probabilities over the app's 28 classes and
converted at a fixed 5 s window.

Model I/O (the same as the mms-v2 release apart from the input normalisation):
  audio    [1, 80000] float32: 16 kHz mono, RAW (not normalised; do not apply MMS normalisation)
  emission [1, 249, 28] float32: log-softmax over the model's 31 tokens, then blank followed by the romanised letters
           in dictionary.json order (a i e n o u t s r m k l d g h y b p w c v j z f ' q x)
Computed in float32 with 8-bit weights: the model was only verified at float precision, and the app runs it on the CPU.

Outputs (flat names; each package rebuilds as X.mlpackage/Manifest.json, .../Data/com.apple.CoreML/model.mlmodel,
.../Data/com.apple.CoreML/weights/weight.bin):
  TUNE8.*  8-bit weights (linear symmetric, per channel)
  dictionary.json, NOTICE.md, source README.md
"""

import hashlib
import json
import os
import shutil
import sys
import urllib.request

import coremltools as ct
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchaudio
from onnx import numpy_helper
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

REVISION = "3564dc1bf90f62ce479b93be173a772d6ca8a279"
BASE = f"https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/{REVISION}/"
ONNX_SIZE = 1262284621
ONNX_SHA256 = "597a1d775df8f7fe3c94310568751ef9253645b4d8cdf21bb7a3da1ab80225a1"
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 80000
LETTERS = "aienoutsrmkldghybpwcvjzf'qx"


def download(name, folder):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print("Downloading", name, flush=True)
        urllib.request.urlretrieve(BASE + name, path)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def class_ids(vocab):
    """Model token ids for the app's classes: blank, then the letters in the app's dictionary order."""
    ids = [vocab["<blank>"]] + [vocab[c] for c in LETTERS]
    assert len(ids) == 28 and len(set(ids)) == 28, ids
    return ids


def torch_weights(onnx_path):
    """Initializers by Wav2Vec2ForCTC state-dict name. Weights exported under generated names (onnx::...) are named
    after the Conv/MatMul that consumes them; MatMul weights are stored transposed."""
    model = onnx.load(onnx_path)
    consumers = {node.input[1]: node for node in model.graph.node
                 if node.op_type in ("Conv", "MatMul") and len(node.input) > 1}
    weights = {}
    for init in model.graph.initializer:
        assert init.data_type == onnx.TensorProto.FLOAT, (init.name, init.data_type)
        array = numpy_helper.to_array(init)
        if init.name.startswith("onnx::"):
            node = consumers[init.name]
            name = node.name.strip("/").rsplit("/", 1)[0].replace("/", ".") + ".weight"
            if node.op_type == "MatMul":
                array = array.T
        else:
            name = init.name.removeprefix("model.")
        weights[name] = torch.from_numpy(np.ascontiguousarray(array))
    del model
    return weights


def build(config_path, onnx_path):
    config = Wav2Vec2Config.from_json_file(config_path)
    config._attn_implementation = "eager"
    model = Wav2Vec2ForCTC(config)
    conv = model.wav2vec2.encoder.pos_conv_embed.conv
    if torch.nn.utils.parametrize.is_parametrized(conv, "weight"):
        torch.nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
    elif hasattr(conv, "weight_g"):
        torch.nn.utils.remove_weight_norm(conv)
    result = model.load_state_dict(torch_weights(onnx_path), strict=True)
    print("Loaded weights", result, flush=True)
    return model.eval()


class Aligner(torch.nn.Module):
    """Raw audio [1, N] -> log probabilities over the app's 28 classes [1, frames, 28]."""

    def __init__(self, inner, ids):
        super().__init__()
        self.inner = inner
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long))

    def forward(self, audio):
        logits = self.inner(audio, return_dict=False)[0]
        return torch.index_select(torch.log_softmax(logits, dim=-1), 2, self.ids)


def test_clip():
    """torchaudio's speech sample, padded to one window (numeric parity, not singing accuracy)."""
    path = torchaudio.utils.download_asset("tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav")
    waveform, rate = torchaudio.load(path)
    waveform = torchaudio.functional.resample(waveform, rate, SAMPLE_RATE)[0].numpy()
    clip = np.zeros((1, CHUNK_SAMPLES), dtype=np.float32)
    clip[0, :min(len(waveform), CHUNK_SAMPLES)] = waveform[:CHUNK_SAMPLES]
    return clip


def log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def quantise_like_coreml(model):
    """Per-output-channel symmetric int8 weights (dequantised), to estimate the 8-bit package's accuracy."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)) and module.weight.numel() >= 2048:
                w = module.weight.flatten(1)
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
                module.weight.copy_(((w / scale).round().clamp(-127, 127) * scale).reshape(module.weight.shape))


def save_package(mlmodel, out_dir, prefix):
    package = os.path.join(out_dir, prefix + ".mlpackage")
    mlmodel.save(package)
    found = sorted(os.path.relpath(os.path.join(root, name), package).replace(os.sep, "/")
                   for root, _, names in os.walk(package) for name in names)
    expected = ["Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin", "Manifest.json"]
    if found != expected:
        sys.exit(f"Unexpected package layout: {found}")
    data = os.path.join(package, "Data", "com.apple.CoreML")
    shutil.copy(os.path.join(package, "Manifest.json"), os.path.join(out_dir, prefix + ".Manifest.json"))
    shutil.copy(os.path.join(data, "model.mlmodel"), os.path.join(out_dir, prefix + ".model.mlmodel"))
    shutil.copy(os.path.join(data, "weights", "weight.bin"), os.path.join(out_dir, prefix + ".weight.bin"))
    shutil.rmtree(package)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "..", "tune-source")
    os.makedirs(work, exist_ok=True)
    onnx_path = download("aligner.onnx", work)
    if os.path.getsize(onnx_path) != ONNX_SIZE or sha256(onnx_path) != ONNX_SHA256:
        sys.exit("aligner.onnx doesn't match the pinned revision")
    config_path = download("config.json", work)
    vocab = json.load(open(download("vocab.json", work)))
    shutil.copy(download("README.md", work), os.path.join(out_dir, "README.md"))
    ids = class_ids(vocab)
    json.dump({"<blank>": 0, **{c: i + 1 for i, c in enumerate(LETTERS)}},
              open(os.path.join(out_dir, "dictionary.json"), "w"), indent=1)

    # Parity: the rebuilt PyTorch model against the published ONNX model.
    clip = test_clip()
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    reference = log_softmax(session.run(["logits"], {"audio": clip})[0].astype(np.float64))[0][:, ids]
    del session
    model = build(config_path, onnx_path)
    aligner = Aligner(model, ids).eval()
    with torch.no_grad():
        rebuilt = aligner(torch.from_numpy(clip))[0].numpy()
    drift = float(np.abs(rebuilt - reference).max())
    agreement = float((rebuilt.argmax(-1) == reference.argmax(-1)).mean())
    print(f"rebuilt vs ONNX: emission {rebuilt.shape}, max |log prob| diff {drift:.5f}, best class agrees on "
          f"{agreement:.1%} of frames", flush=True)
    if rebuilt.shape != (249, 28) or drift > 0.01 or agreement < 0.999:
        sys.exit("The rebuilt model doesn't match the ONNX model")

    traced = torch.jit.trace(aligner, torch.from_numpy(clip))
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=(1, CHUNK_SAMPLES), dtype=np.float32)],
        outputs=[ct.TensorType(name="emission", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = (
        "Tune Studio singing aligner (MMS-300M wav2vec2 fine-tuned on sung lyrics). Input: 5 s of raw 16 kHz mono "
        "audio. Output: [1, 249, 28] log probabilities per 20 ms frame over dictionary.json (blank = 0).")
    mlmodel.author = "tuneperfect (Tune Studio); base model Meta MMS via MahmoudAshraf; converted by jigglypuff-models"
    mlmodel.license = "CC-BY-NC-4.0"
    del traced
    config = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
                                                                 granularity="per_channel", weight_threshold=2048))
    save_package(ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config), out_dir, "TUNE8")
    del mlmodel

    # Accuracy of the 8-bit weights on the same clip (Core ML itself can't run on Linux).
    quantise_like_coreml(model)
    with torch.no_grad():
        quantised = aligner(torch.from_numpy(clip))[0].numpy()
    print(f"8-bit weights: max |log prob| diff {np.abs(quantised - rebuilt).max():.4f}, best class agrees on "
          f"{(quantised.argmax(-1) == rebuilt.argmax(-1)).mean():.1%} of frames", flush=True)

    with open(os.path.join(out_dir, "NOTICE.md"), "w") as f:
        f.write(
            "# Tune Studio singing aligner, Core ML conversion\n\n"
            "Source: [tuneperfect/tunestudio-aligner](https://huggingface.co/tuneperfect/tunestudio-aligner) at "
            f"revision `{REVISION}` (`aligner.onnx`, SHA-256 `{ONNX_SHA256}`), based on "
            "[MahmoudAshraf/mms-300m-1130-forced-aligner](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner) "
            "(Meta MMS). Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use "
            "with attribution.\n\n"
            "Changes: weights mapped into transformers' Wav2Vec2ForCTC; log-softmax over the 31 tokens followed by "
            "selecting blank and the 27 romanised letters in the order of dictionary.json; fixed 5 s input; converted "
            "to a Core ML ML Program with 8-bit per-channel symmetric weights. The source README is included.\n")
    print("Files:", sorted(os.listdir(out_dir)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
