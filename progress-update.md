# Distortion Recovery — Progress Update

## What's Done

### Stage 1: MelDenoiser (complete)
- Trained 72,000 steps on A10G in a single ~7.5h run (faster than the projected 3×8h)
- Final val loss: 0.1974, train loss: 0.1926 — converged cleanly
- Checkpoint: `/data/checkpoints/mel_denoiser/best.pt` on the `distortion-recovery-data` volume
- Confirmed working: running inference with Griffin-Lim vocoder, guitar notes are audible
  underneath the phase artifacts, proving the mel denoising is functioning

### Stage 2: HiFi-GAN (abandoned)
- Trained 50K steps from scratch on A10G — produced harsh static
- Root cause 1: 50K steps is far too few for a from-scratch neural vocoder (~800K–1M needed)
- Root cause 2: mel loss during training was corrupted — our `log10` mel was compared against
  HiFi-GAN's `ln` mel inside the training loop (2.3× scale mismatch)
- Root cause 3: our `F_MAX=8000` was incompatible with any standard pre-trained vocoder

---

## Architecture Change: BigVGAN-v2 replaces HiFi-GAN

Rather than training Stage 2 for ~10× longer (prohibitive cost), the pipeline now uses
**NVIDIA's BigVGAN-v2 pre-trained weights** (`nvidia/bigvgan_v2_44khz_128mel_512hop`).

This model's config matches ours exactly — with two adjustments made to align:

| Parameter    | Old (HiFi-GAN era) | New (BigVGAN-v2) |
|--------------|--------------------|------------------|
| `F_MAX`      | 8000 Hz            | 22050 Hz (Nyquist) |
| Log compression | `log10`         | `ln` (natural log) |
| `SAMPLE_RATE`| 44100              | 44100 ✓ |
| `N_FFT`      | 2048               | 2048 ✓ |
| `HOP_LENGTH` | 512                | 512 ✓ |
| `N_MELS`     | 128                | 128 ✓ |
| Filterbank norm | slaney          | slaney ✓ |

BigVGAN-v2 is a state-of-the-art neural vocoder trained on diverse audio. No Stage 2
training is needed at all — saving ~$27.50 and 24 GPU-hours.

---

## Files Changed

- `src/mel_denoiser/audio_utils.py` — F_MAX 8000→22050, log10→ln
- `tests/test_mel_denoiser.py` — updated floor check for ln scale
- `modal_apps/inference.py` — replaced HiFi-GAN/Griffin-Lim with BigVGAN-v2

---

## Next Steps

### 1. Retrain Stage 1 (~7.5h, ~$9)
Because `audio_utils.py` changed (F_MAX and log compression), the existing MelDenoiser
checkpoint is no longer valid — it was trained on a different mel format. Need to retrain.

```bash
# Regenerate training splits with new mel format baked in
modal run modal_apps/prepare_data.py::create_splits

# Smoke test
modal run modal_apps/train_mel_denoiser.py::smoke_test

# Full training run (resumes are fine but start fresh since format changed)
modal run --detach modal_apps/train_mel_denoiser.py::train --no-resume
```

> Note: pass `--no-resume` (or `resume=False`) to start from step 0, since the old
> checkpoint was trained on the old mel format and is incompatible.

### 2. Deploy and test inference
```bash
modal deploy modal_apps/inference.py
modal run modal_apps/inference.py::recover_local --audio-path your_distorted_guitar.wav
```

### 3. Integrate with fretwise-inference orchestrator
Once inference sounds good, the orchestrator in `fretwise-inference/modal_apps/orchestrator.py`
already has the hook — just ensure the `use_distortion_recovery` option is enabled.

---

## Revised Cost & Time Estimate

| Step | Command | Cost | Time |
|------|---------|------|------|
| Retrain Stage 1 | `train_mel_denoiser.py::train` | ~$9 | ~7.5h |
| Deploy + test | `modal deploy inference.py` | ~$1 | — |
| **Total remaining** | | **~$10** | **~8h** |

Previous Stage 2 training cost ($27.50, 24h) is eliminated entirely.
