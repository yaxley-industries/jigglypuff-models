# jigglypuff-models

Open-source audio models converted to Apple formats for the Jigglypuff iPhone app, with the scripts that convert
them. The app downloads the files from this repository's releases and checks their SHA-256.

## RMVPE (vocal pitch)

`rmvpe/convert.py` converts RMVPE, a model that finds the pitch of the singing voice even with music underneath, to
a Core ML package (fp16). Run the **Convert RMVPE** workflow to publish a release.

- Input `mel` `[1, 128, 1024]`: log-mel spectrogram of 16 kHz mono audio (centred reflect-padded STFT, periodic
  Hann window 1024, hop 160, 128 HTK mel bands from 30 to 8000 Hz with Slaney normalisation, `log(max(x, 1e-5))`),
  zero-padded to 1024 frames (10.24 s).
- Output `salience` `[1, 1024, 360]`: per-frame pitch salience, 20-cent bins starting at 1997.38 cents (32.70 Hz).
  Pitch = weighted mean of the 9 bins around the peak; frames whose peak is at most 0.03 are unvoiced.
- `golden_*.f32` (little-endian float32) and `golden.json`: a synthetic sung phrase with its mel spectrogram, the
  filterbank, salience and pitch, for testing an app's own front end and decoder.

## Licences and credits

- RMVPE: Haojie Wei et al., "RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music", Interspeech
  2023 (arXiv:2306.15412).
- Network code (`rmvpe/model.py`): RVC-Project/Retrieval-based-Voice-Conversion-WebUI, MIT License.
- Weights: `rmvpe.pt` from Hugging Face `lj1995/VoiceConversionWebUI` (MIT).
- This repository's scripts: MIT License (see `LICENSE`).
