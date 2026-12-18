"""Converts RMVPE (vocal pitch estimation) to a Core ML package for iPhone and writes reference data.

Usage: python rmvpe/convert.py OUT_DIR

Outputs (flat file names, uploaded as release assets):
  RMVPE.Manifest.json, RMVPE.model.mlmodel, RMVPE.weight.bin   the .mlpackage, split up
      (rebuild as RMVPE.mlpackage/Manifest.json, .../Data/com.apple.CoreML/model.mlmodel,
       .../Data/com.apple.CoreML/weights/weight.bin)
  golden.json + golden_*.f32       reference data for the app's own front end and decoder
"""

import hashlib
import json
import os
import shutil
import sys
import urllib.request

import coremltools as ct
import numpy as np
import torch
from librosa.filters import mel as mel_filters

sys.path.insert(0, os.path.dirname(__file__))
from model import E2E  # noqa: E402

WEIGHTS_URL = (
    "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/"
    "e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt"
)
WEIGHTS_SHA256 = "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"

SAMPLE_RATE = 16000
N_FFT = 1024
HOP = 160
N_MELS = 128
FMIN = 30
FMAX = 8000
CLAMP = 1e-5
# Model input length in mel frames (10.24 s). The U-Net needs a multiple of 32.
FRAMES = 1024
THRESHOLD = 0.03


def download_weights(path):
    if not os.path.exists(path):
        print("Downloading", WEIGHTS_URL)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != WEIGHTS_SHA256:
        sys.exit(f"rmvpe.pt SHA-256 mismatch: {digest}")


def mel_basis():
    """RVC's filterbank: librosa HTK mels with Slaney area normalisation, [128, 513]."""
    return mel_filters(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, htk=True).astype(np.float32)


def log_mel(audio, basis):
    """RVC's MelSpectrogram: centred reflect-padded STFT, periodic Hann, magnitude, mel, log(max(x, 1e-5))."""
    x = torch.from_numpy(audio).float().unsqueeze(0)
    spec = torch.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=torch.hann_window(N_FFT),
                      center=True, return_complex=True)
    magnitude = spec.abs()[0]
    return torch.log(torch.clamp(torch.from_numpy(basis) @ magnitude, min=CLAMP)).numpy()


def decode(salience, threshold=THRESHOLD):
    """RVC's to_local_average_cents + decode: weighted mean of the 9 bins around the peak -> Hz (0 = unvoiced)."""
    cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))
    center = np.argmax(salience, axis=1) + 4
    padded = np.pad(salience, ((0, 0), (4, 4)))
    f0 = np.zeros(salience.shape[0], dtype=np.float32)
    for i in range(salience.shape[0]):
        window = padded[i, center[i] - 4:center[i] + 5]
        cents = np.sum(window * cents_mapping[center[i] - 4:center[i] + 5]) / np.sum(window)
        if np.max(padded[i]) > threshold:
            f0[i] = 10 * 2 ** (cents / 1200)
    return f0


def golden_audio():
    """A synthetic sung phrase: four notes with vibrato and breaths between them, plus a little noise."""
    rng = np.random.default_rng(7)
    t = np.arange(int(4.0 * SAMPLE_RATE)) / SAMPLE_RATE
    audio = np.zeros_like(t)
    for start, midi in [(0.2, 60), (1.2, 64), (2.2, 67), (3.0, 65)]:
        length = 0.8 if start < 3 else 0.9
        mask = (t >= start) & (t < start + length)
        local = t[mask] - start
        hz = 440 * 2 ** ((midi - 69) / 12) * 2 ** (0.4 * np.sin(2 * np.pi * 5.5 * local) / 12 * np.minimum(local / 0.3, 1))
        phase = 2 * np.pi * np.cumsum(hz) / SAMPLE_RATE
        envelope = np.minimum(1, local / 0.05) * np.minimum(1, (length - local) / 0.08)
        for harmonic, amplitude in enumerate([1.0, 0.6, 0.45, 0.3, 0.2, 0.12, 0.08], start=1):
            audio[mask] += 0.15 * amplitude * envelope * np.sin(harmonic * phase)
    audio += 0.003 * rng.standard_normal(len(t))
    return audio.astype(np.float32)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    weights = os.path.join(out_dir, "..", "rmvpe.pt")
    download_weights(weights)

    model = E2E(4, 1, (2, 2))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.float().eval()

    # Reference data: audio -> mel (padded with zeros to FRAMES like the app does) -> salience -> f0.
    basis = mel_basis()
    audio = golden_audio()
    mel = log_mel(audio, basis)
    frames = mel.shape[1]
    padded = np.zeros((N_MELS, FRAMES), dtype=np.float32)
    padded[:, :frames] = mel
    with torch.no_grad():
        salience = model(torch.from_numpy(padded).unsqueeze(0))[0, :frames].numpy()
    f0 = decode(salience)
    voiced = f0[f0 > 0]
    print(f"golden: {frames} frames, {len(voiced)} voiced, median {np.median(voiced):.1f} Hz")

    for name, array in [("audio", audio), ("mel", padded), ("mel_basis", basis), ("salience", salience), ("f0", f0)]:
        array.astype("<f4").tofile(os.path.join(out_dir, f"golden_{name}.f32"))
    json.dump({"sample_rate": SAMPLE_RATE, "n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS, "fmin": FMIN, "fmax": FMAX,
               "clamp": CLAMP, "frames": FRAMES, "threshold": THRESHOLD, "golden_frames": frames,
               "shapes": {"audio": list(audio.shape), "mel": list(padded.shape), "mel_basis": list(basis.shape),
                          "salience": list(salience.shape), "f0": list(f0.shape)}},
              open(os.path.join(out_dir, "golden.json"), "w"), indent=2)

    example = torch.zeros(1, N_MELS, FRAMES)
    traced = torch.jit.trace(model, example)
    with torch.no_grad():
        check = traced(torch.from_numpy(padded).unsqueeze(0))[0, :frames].numpy()
    print("traced vs eager max diff", float(np.abs(check - salience).max()))

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mel", shape=example.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="salience", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = (
        "RMVPE vocal pitch salience. Input: log-mel [1,128,1024] (16 kHz, n_fft 1024, hop 160, HTK mels 30-8000 Hz, "
        "log clamp 1e-5, zero-padded). Output: [1,1024,360] salience, 20-cent bins from 1997.38 cents (32.70 Hz)."
    )
    mlmodel.license = "MIT (RVC-Project; weights lj1995/VoiceConversionWebUI)"
    package = os.path.join(out_dir, "RMVPE.mlpackage")
    mlmodel.save(package)

    found = sorted(os.path.relpath(os.path.join(root, name), package).replace(os.sep, "/")
                   for root, _, names in os.walk(package) for name in names)
    expected = ["Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin", "Manifest.json"]
    if found != expected:
        sys.exit(f"Unexpected package layout: {found}")
    data = os.path.join(package, "Data", "com.apple.CoreML")
    shutil.copy(os.path.join(package, "Manifest.json"), os.path.join(out_dir, "RMVPE.Manifest.json"))
    shutil.copy(os.path.join(data, "model.mlmodel"), os.path.join(out_dir, "RMVPE.model.mlmodel"))
    shutil.copy(os.path.join(data, "weights", "weight.bin"), os.path.join(out_dir, "RMVPE.weight.bin"))
    shutil.rmtree(package)
    print("Package files:", sorted(os.listdir(out_dir)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
