"""Converts Meta's MMS forced aligner (torchaudio MMS_FA) to Core ML (fp16 and 8-bit) plus reference data.

Usage: python mms/convert.py OUT_DIR

The model takes 5 s of 16 kHz mono audio that the app has already normalised (zero mean, unit variance over the
chunk, as torchaudio's layer_norm does; done in the app to avoid fp16 overflow) and returns per-frame log
probabilities (20 ms frames) over the romanised character dictionary (blank = 0).

Outputs (flat names; each package rebuilds as X.mlpackage/Manifest.json, .../Data/com.apple.CoreML/model.mlmodel,
.../Data/com.apple.CoreML/weights/weight.bin):
  MMS.*        fp16 package          MMS8.*       8-bit weights (linear symmetric, per channel)
  dictionary.json, golden.json, golden_*.f32   reference data for the app's normaliser and aligner
"""

import json
import os
import shutil
import sys

import coremltools as ct
import numpy as np
import torch
import torchaudio
from torchaudio.pipelines import MMS_FA

SAMPLE_RATE = 16000
# 5 s: short enough for the iPhone's Neural Engine (on the GPU, 20 s windows aborted in Metal's graph compiler).
CHUNK_SAMPLES = 5 * SAMPLE_RATE
TRANSCRIPT = "i had that curiosity beside me at this moment"


def frames_for(samples):
    return (samples - 400) // 320 + 1


class Aligner(torch.nn.Module):
    """Normalised waveform [1, N] -> log probabilities [1, frames, tokens]."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, waveform):
        emission, _ = self.inner(waveform)
        return torch.log_softmax(emission, dim=-1)


def remove_weight_norms(module):
    """Bakes weight-normalised weights (the positional convolution) into plain ones for tracing."""
    for m in list(module.modules()):
        if torch.nn.utils.parametrize.is_parametrized(m, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        elif hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            torch.nn.utils.remove_weight_norm(m)
    for m in module.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear)) and not isinstance(getattr(m, "weight", None), torch.Tensor):
            sys.exit(f"Weight missing after removing weight norm: {m}")


def fresh_aligner():
    model = Aligner(MMS_FA.get_model(with_star=False).model).eval()
    remove_weight_norms(model)
    return model


def normalise(x):
    x = x.astype(np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-5)).astype(np.float32)


def quantise_like_coreml():
    """Per-output-channel symmetric int8 weights (dequantised), to estimate the 8-bit package's accuracy."""
    quantised = fresh_aligner()
    with torch.no_grad():
        for m in quantised.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d)) and m.weight.numel() >= 2048:
                w = m.weight
                flat = w.reshape(w.shape[0], -1)
                scale = flat.abs().amax(dim=1).clamp(min=1e-12) / 127
                q = torch.round(flat / scale[:, None]).clamp(-127, 127)
                m.weight.copy_((q * scale[:, None]).reshape(w.shape))
    return quantised.eval()


def spans(emission, tokens):
    aligned, scores = torchaudio.functional.forced_align(
        torch.from_numpy(np.ascontiguousarray(emission))[None], torch.tensor([tokens], dtype=torch.int32), blank=0)
    merged = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp())
    return aligned[0].numpy(), scores[0].numpy(), [(s.token, s.start, s.end, float(s.score)) for s in merged]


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
    full = MMS_FA.get_model(with_star=False).eval()
    model = fresh_aligner()
    dictionary = MMS_FA.get_dict(star=None)
    json.dump(dictionary, open(os.path.join(out_dir, "dictionary.json"), "w"), indent=1)

    # Reference: torchaudio's speech sample with its transcript, padded to one chunk like the app does.
    path = torchaudio.utils.download_asset("tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav")
    waveform, rate = torchaudio.load(path)
    waveform = torchaudio.functional.resample(waveform, rate, SAMPLE_RATE)[0].numpy()
    real_frames = frames_for(len(waveform))
    chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    chunk[:len(waveform)] = waveform
    normalised = normalise(chunk)
    tokens = [dictionary[c] for word in TRANSCRIPT.split() for c in word]
    word_lengths = [len(word) for word in TRANSCRIPT.split()]

    with torch.no_grad():
        emission = model(torch.from_numpy(normalised)[None])[0].numpy()
        reference = torch.log_softmax(full(torch.from_numpy(waveform)[None])[0][0], dim=-1).numpy()
        same_input = torch.log_softmax(full(torch.from_numpy(normalised)[None])[0][0], dim=-1).numpy()
    print("emission", emission.shape, "frames for the clip", real_frames)
    drift = float(np.abs(same_input - emission).max())
    agreement = float((same_input.argmax(-1) == emission.argmax(-1)).mean())
    print(f"baked weights vs torchaudio model on the same input: max |log prob| diff {drift:.4f}, "
          f"best token agrees on {agreement:.1%} of frames")
    if drift > 0.1 or agreement < 0.99:
        sys.exit("Removing weight norm changed the model")
    aligned, scores, merged = spans(emission[:real_frames], tokens)
    reference_spans = spans(reference, tokens)[2]
    shift = max(max(abs(a[1] - b[1]), abs(a[2] - b[2])) for a, b in zip(merged, reference_spans))
    print("padded, normalised chunk vs torchaudio on the clip: max token boundary shift", shift, "frames")

    with torch.no_grad():
        quantised = quantise_like_coreml()(torch.from_numpy(normalised)[None])[0].numpy()
    q_spans = spans(quantised[:real_frames], tokens)[2]
    q_shift = max(max(abs(a[1] - b[1]), abs(a[2] - b[2])) for a, b in zip(merged, q_spans))
    print(f"8-bit weights: max |log prob| diff {np.abs(quantised - emission)[:real_frames].max():.4f}, "
          f"max token boundary shift {q_shift} frames")

    for name, array in [("audio", waveform), ("normalised", normalised), ("emission", emission[:real_frames]),
                        ("scores", scores)]:
        np.asarray(array, dtype="<f4").tofile(os.path.join(out_dir, f"golden_{name}.f32"))
    json.dump({"sample_rate": SAMPLE_RATE, "chunk_samples": CHUNK_SAMPLES, "chunk_frames": frames_for(CHUNK_SAMPLES),
               "frame_seconds": 0.02, "transcript": TRANSCRIPT, "tokens": tokens, "word_lengths": word_lengths,
               "real_frames": int(real_frames), "token_count": len(dictionary),
               "aligned": [int(t) for t in aligned], "spans": [[int(t), int(s), int(e), sc] for t, s, e, sc in merged],
               "torchaudio_shift_frames": int(shift), "int8_max_shift_frames": int(q_shift)},
              open(os.path.join(out_dir, "golden.json"), "w"), indent=1)

    traced = torch.jit.trace(model, torch.zeros(1, CHUNK_SAMPLES))
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=(1, CHUNK_SAMPLES), dtype=np.float32)],
        outputs=[ct.TensorType(name="emission", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = (
        "MMS forced aligner (wav2vec2, 1130 languages). Input: 5 s of 16 kHz mono audio normalised to zero mean and "
        "unit variance. Output: [1, 249, 28] log probabilities per 20 ms frame over dictionary.json (blank = 0).")
    mlmodel.license = "CC-BY-NC-4.0 (Meta MMS)"
    save_package(mlmodel, out_dir, "MMS")
    config = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
                                                                 granularity="per_channel", weight_threshold=2048))
    save_package(ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config), out_dir, "MMS8")
    print("Files:", sorted(os.listdir(out_dir)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
