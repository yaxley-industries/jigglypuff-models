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

## MMS forced aligner (lyrics timing)

`mms/convert.py` converts Meta's MMS forced aligner (torchaudio `MMS_FA`, wav2vec2, 1130 languages) to Core ML:
`MMS.*` (fp16) and `MMS8.*` (8-bit weights, linear symmetric per channel). Run the **Convert MMS aligner** workflow.

- Input `audio` `[1, 80000]`: 5 s of 16 kHz mono audio, normalised to zero mean and unit variance over the chunk
  (torchaudio does this with `layer_norm`; the app does it in double precision to avoid fp16 overflow). Release
  `mms-v1` took 20 s windows (`[1, 320000]` → `[1, 999, 28]`), which aborted in Metal's graph compiler on an iPhone
  GPU; run the model on the Neural Engine and CPU (`.cpuAndNeuralEngine`), not the GPU.
- Output `emission` `[1, 249, 28]`: log probabilities per 20 ms frame over `dictionary.json` (blank = 0, romanised
  `a`-`z` and `'`). Align a known, romanised transcript with CTC forced alignment
  (`torchaudio.functional.forced_align`).
- `golden_*.f32` / `golden.json`: torchaudio's speech sample with its transcript: normalised input, emissions and
  the forced alignment, plus the measured boundary shift of the 8-bit weights.
- Licence: the MMS weights are **CC-BY-NC-4.0 (non-commercial)**.

The `.cpuAndNeuralEngine` advice above is out of date: on an iPhone 16 the Neural Engine compile of this model never
finished, so the app now runs it on the CPU only (`.cpuOnly`), as it does the singing aligner below.

## Tune Studio singing aligner (lyrics timing for sung English)

`tune/convert.py` converts the [Tune Studio aligner](https://huggingface.co/tuneperfect/tunestudio-aligner) (MMS-300M
wav2vec2 fine-tuned on sung lyrics from UltraStar charts, CC BY-NC 4.0) to Core ML: `TUNE8.*` (8-bit weights, float32
compute). Run the **Convert Tune Studio aligner** workflow. The ONNX weights are mapped back into transformers'
`Wav2Vec2ForCTC` and checked against ONNX Runtime before conversion.

- Input `audio` `[1, 80000]`: 5 s of **raw** 16 kHz mono audio (unlike MMS, not normalised).
- Output `emission` `[1, 249, 28]`: log-softmax over the model's 31 tokens, then blank and the 27 romanised letters
  in `dictionary.json` order, so it is a drop-in for the MMS emissions in a CTC forced aligner.
- On held-out sung English and German (CSD, JamendoLyrics) it cut word-onset error from about 250 ms to 45 ms
  compared with MMS; it is worse than MMS on Japanese, so use it for English only.
- `NOTICE.md` in the release records the attribution and changes.

## Licences and credits

- RMVPE: Haojie Wei et al., "RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music", Interspeech
  2023 (arXiv:2306.15412).
- Network code (`rmvpe/model.py`): RVC-Project/Retrieval-based-Voice-Conversion-WebUI, MIT License.
- Weights: `rmvpe.pt` from Hugging Face `lj1995/VoiceConversionWebUI` (MIT).
- This repository's scripts: MIT License (see `LICENSE`).
