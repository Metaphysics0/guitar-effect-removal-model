# Distortion Recovery — Progress & Next Steps

## Goal

FretWise's transcription model (YourMT3+) was trained on clean/DI guitar recordings. When given a distorted electric guitar signal, it struggles because the spectrogram looks nothing like what it trained on — accuracy drops from ~6/10 on clean electric to ~3/10 on distorted.

This repo implements a preprocessing step that runs **before** YourMT3+ transcription: convert distorted guitar audio → pseudo-DI (clean) audio. The transcription model then receives something closer to what it knows how to handle.

The approach is a two-stage neural pipeline from Lee et al. (DAFx 2024):

```
distorted guitar
      │
      ▼
[Stage 1] Mel Denoiser Transformer
      │  cleans the Mel spectrogram
      ▼
[Stage 2] HiFi-GAN Vocoder
      │  reconstructs a waveform from the clean Mel
      ▼
pseudo-DI audio → YourMT3+ → MIDI
```

When deployed, callers pass `"use_distortion_recovery": true` in the options dict to the existing orchestrator. All other callers are unaffected.

---

## What's Built

### Source code (`src/mel_denoiser/`)
- **`audio_utils.py`** — Single source of truth for all audio constants. Everything imports from here: `SAMPLE_RATE=44100`, `N_FFT=2048`, `HOP_LENGTH=512`, `N_MELS=128`, `CLIP_SECONDS=4.0`.
- **`model.py`** — `MelDenoiser` transformer (~39.9M params). Architecture: 8 transformer blocks, each with pre-norm self-attention + ConvFFN (two Conv1d layers, kernel=9, GELU). Input/output: log-Mel spectrogram `(B, T, 128)`. Loss during training: L1.

### Modal apps (`modal_apps/`)
- **`prepare_data.py`** — Data pipeline: download EGDB distorted tracks from Zenodo, augment GOAT DI via Pedalboard, slice everything into 4-second clips, write `train/val/test.jsonl`.
- **`train_mel_denoiser.py`** — Stage 1 training on A10G. AdamW lr=1e-5, AMP, checkpoint resume. 8-hour sessions targeting ~65–72K steps total.
- **`train_hifigan.py`** — Stage 2 HiFi-GAN fine-tuning on A10G. Starts from pretrained V1 weights (jik876). 25-hour session targeting 50K steps.
- **`inference.py`** — `DistortionRecoveryModel` deployed on T4. Processes arbitrary-length audio with 50% overlapping 4-second windows + Hanning cross-fade. Called via `modal.Cls.from_name("distortion-recovery", "DistortionRecoveryModel")`.

### Tests
- **`tests/test_mel_denoiser.py`** — 19 CPU unit tests. All passing. Covers output shapes, parameter count, loss decrease, gradient flow, Mel computation, overlap-add.

### Integration
- **`fretwise-inference/modal_apps/orchestrator.py`** — Modified `transcribe_guitar()` to call `DistortionRecoveryModel().recover.remote()` when `options["use_distortion_recovery"] == True`. Graceful fallback on failure.

---

## Data Status

### `distortion-recovery-data` volume
| Path | Contents | Status |
|---|---|---|
| `egdb/distorted/{train,valid,test}/` | 240 EGDB distorted tracks (BIAS FX2) | ✅ Downloaded |
| `egdb/clean/` | EGDB DI recordings | ❌ Not available (Google Drive only) |
| `goat_augmented/distorted/` | 516 GOAT DI × 3 Pedalboard augmentations | ✅ Done |
| `goat_augmented/clean/` | 516 paired clean DI tracks | ✅ Done |
| `splits/` | train/val/test JSONL clip manifests | ⬜ Not yet run |
| `clips/` | 4-second wav clips | ⬜ Not yet run |
| `checkpoints/mel_denoiser/` | Stage 1 training checkpoints | ⬜ Not yet trained |
| `checkpoints/hifigan/` | Stage 2 training checkpoints | ⬜ Not yet trained |

### `yourmt3-data` volume (cleaned up)
- `audio/` — 172 GOAT DI files (`item_NNN_di.wav`), amp files and cabs removed.

### Notes on EGDB
The Zenodo zip only contains the **distorted** (wet) tracks. The clean DI recordings require manual download from the [EGDB project page](https://ss12f32v.github.io/Guitar-Transcription/) (Google Drive). Without them, training uses GOAT-only data. EGDB DI can be added later by uploading to `/data/egdb/clean/<id>.wav`.

---

## Next Steps (in order)

### Step 1 — Create clips & splits (~$0.10, T4)
```bash
modal run modal_apps/prepare_data.py::create_splits
```
Slices the 516 augmented pairs into 4-second clips, writes `train/val/test.jsonl`. With 5% carved for val and test (GOAT-only mode), expect ~10K–15K train clips.

### Step 2 — Smoke test Stage 1 (~$0.06, T4, ~5 min)
```bash
modal run modal_apps/train_mel_denoiser.py::smoke_test
```
Confirms the model builds in the container and can do a forward pass. Run this before committing to an 8-hour A10G session.

### Step 3 — Train Stage 1, 3× 8-hour runs (~$26, A10G)
```bash
modal run modal_apps/train_mel_denoiser.py::train          # run 1
modal run modal_apps/train_mel_denoiser.py::train          # run 2 (auto-resumes)
modal run modal_apps/train_mel_denoiser.py::train          # run 3 (auto-resumes)
```
Target: ~65–72K steps total. Checkpoints saved every 500 steps. Best checkpoint saved as `checkpoints/mel_denoiser/best.pt`.

### Step 4 — Smoke test Stage 2 (~$0.06, T4, ~5 min)
```bash
modal run modal_apps/train_hifigan.py::smoke_test
```
Confirms HiFi-GAN imports from the vtuber-plan fork and does a forward pass.

### Step 5 — Fine-tune Stage 2 (~$27.50, A10G, 25 hours)
```bash
modal run modal_apps/train_hifigan.py::train
```
Starts from pretrained HiFi-GAN V1 weights, fine-tunes for 50K steps.

### Step 6 — Deploy & test (~$1)
```bash
modal deploy modal_apps/inference.py
modal run modal_apps/inference.py::recover_local --audio-path /path/to/distorted.wav
```
Listen to the output. It should sound noticeably less distorted / closer to a DI signal.

### Step 7 — End-to-end validation (free)
Call the orchestrator with the flag enabled on a known distorted guitar recording and compare MIDI accuracy with and without recovery.

---

## Budget Tracking

| Step | Estimated | Status |
|---|---|---|
| Data prep & upload | ~$1 | ✅ Done (~$0.59) |
| Stage 1 smoke test | ~$0.06 | ⬜ |
| Stage 1 training (3 × 8h A10G) | ~$26 | ⬜ |
| Stage 2 smoke test | ~$0.06 | ⬜ |
| Stage 2 fine-tuning (25h A10G) | ~$27.50 | ⬜ |
| Deploy + inference test | ~$1 | ⬜ |
| **Total training subtotal** | **~$56** | |
| Reserve for inference | ~$194 | |
