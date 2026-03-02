# FretWise.ai: the state of AI guitar transcription and how to win

**No single model has solved distorted guitar transcription as of February 2026.** The field has advanced incrementally since YourMT3+ launched in mid-2024, but every approach — MIROS, SynthTab pretraining, GOAT fine-tuning — delivers marginal or negative results on high-gain electric guitar in full band mixes. The most promising path forward is not a model swap but a **multi-stage pipeline upgrade**: better source separation (Mel-Band RoFormer), optional distortion recovery preprocessing, tone-conditioned transcription (TIT architecture), and AI-powered fretting (Fretting-Transformer). This report provides a concrete game plan to beat Songsterr — the current quality leader — on a $250 Modal budget.

The core challenge remains fundamentally data-limited. The largest real electric guitar dataset (GOAT) contains just **5.9 hours of DI recordings** — compared to piano's 200-hour MAESTRO with perfect MIDI alignment from Disklavier. Until a "MAESTRO for guitar" exists (requiring hex-pickup capture at scale), progress will come from smarter architectures and augmentation, not simply more training. The good news: several 2025 papers have identified specific techniques — tone embeddings, effect removal, and online amp augmentation — that directly address the distorted guitar domain gap your pipeline struggles with.

---

## Why your previous approaches failed and what the research says

Understanding *why* SynthTab pretraining, GOAT fine-tuning, and MIROS integration each disappointed is critical before choosing a new direction.

**SynthTab pretraining was catastrophic** because of a compounding domain gap. SynthTab renders audio from DadaGP tablatures using commercial VST plugins, producing synthetic audio that fundamentally lacks real performance nuances — pick attack variation, string noise, micro-timing imperfections. Worse, a documented rendering bug causes **~80.8% of acoustic guitar tracks** to drop same-pitched sequential notes. SynthTab was designed for TabCNN (a simple CNN), not encoder-decoder transformers like YourMT3+. The task mismatch (tablature targets vs. MIDI targets) and architecture incompatibility meant pretraining introduced systematic errors rather than useful priors.

**GOAT fine-tuning degraded performance** for several interconnected reasons. GOAT contains solo DI guitar — fine-tuning on isolated solo recordings made YourMT3+ *worse* at handling guitar-in-mix scenarios via catastrophic forgetting of multi-instrument context. The **5.9 hours of real data plus 29.5 hours of NAM-augmented audio** is tiny relative to YourMT3+'s original training corpus (MAESTRO, Slakh, GuitarSet, MusicNet combined). The GOAT paper's own Whisper-based audio-to-DadaGP experiment also "performed poorly" — the authors themselves acknowledge this pipeline hasn't converged. Critically, NAM augmentation without tone conditioning just adds noise: YourMT3+ has no mechanism to separate tonal variation from pitch content.

**MIROS gives only ~0.6% improvement** — now confirmed by the 2025 AMT Challenge results at NeurIPS. MIROS (MusicFM encoder + YourMT3+ decoder) won with F1=0.5998 versus YourMT3+'s F1=0.5938. The improvement is real but context-dependent: MIROS actually *underperformed* YourMT3+ on Slakh2100, suggesting YourMT3+ may be Slakh-overfit while MIROS generalizes slightly better to unseen data. For your use case, **the ~50% implementation effort for 0.6% gain is not justified** — the bottleneck is not the encoder architecture but the absence of guitar-specific conditioning and training data.

---

## The pipeline that could beat Songsterr

Based on a synthesis of every relevant 2025-2026 paper, the optimal FretWise pipeline has **five stages**, each addressable with existing research. Here is the recommended architecture ranked by impact-per-engineering-effort:

**Stage 1 — Source separation: Mel-Band RoFormer replaces Demucs.** BS-RoFormer won SDX'23 and its mel-band variant (Mel-RoFormer) outperforms it on most stems. The MVSep community has trained guitar-specific checkpoints rated **4.8/5 by 700+ users with 126K+ monthly uses**. ZFTurbo's open-source Music-Source-Separation-Training repository supports training custom guitar models on A6000 GPUs. Upgrading from htdemucs_6s to Mel-Band RoFormer should meaningfully reduce bleed and artifacts in the separated guitar stem. This is a near-drop-in replacement with open weights available.

**Stage 2 — Distortion recovery (optional but high-impact).** Lee et al. (DAFx 2024) demonstrated a two-stage distortion removal approach: purify the mel-spectrogram with a denoiser, then reconstruct a pseudo-DI waveform via neural vocoder. This has *not* been benchmarked end-to-end for AMT, but the components exist. Applied after source separation, this could convert a distorted guitar stem into something closer to the clean DI signals that transcription models handle well. This is experimental but addresses the root cause of your accuracy problems.

**Stage 3 — Transcription: Tone-Informed Transformer (TIT) architecture.** This April 2025 paper is the **single most relevant advance for your distorted guitar problem**. Rather than removing distortion or ignoring tone, TIT *conditions* on it — a contrastive tone encoder extracts embeddings from amp-rendered audio, injected via cross-attention into an hFT-Transformer. Trained on EGDB-PG (256 amp/cabinet combos), TIT outperforms all baselines across low-gain, crunch, and high-gain categories. The key insight: treating tone as a conditioning variable rather than noise to remove is more principled and effective. You could implement this with your existing YourMT3+ decoder by adding tone-embedding cross-attention layers rather than rebuilding from scratch.

**Stage 4 — MIDI-to-tablature: Fretting-Transformer.** This June 2025 paper achieves **100% pitch accuracy and 72.19% tab accuracy** with post-processing, and a **6.04/7 playability score** (versus 3.32-4.69 for commercial tools like Guitar Pro's built-in converter). It's a T5-based encoder-decoder trained on DadaGP that supports tuning and capo conditioning. Code isn't publicly released, but the architecture (halved t5-small with event-based tokenization) is fully described and implementable. This replaces your current naive MIDI→GP conversion and is likely the single highest-impact, lowest-effort upgrade.

**Stage 5 — Guitar Pro output via PyGuitarPro + alphaTab rendering.** PyGuitarPro writes GP3-GP5 files programmatically. alphaTab renders them in-browser with full technique notation support (bends, slides, hammer-ons, palm mutes) and built-in MIDI playback via Web Audio API.

---

## How the competitors stack up in February 2026

**Songsterr is the quality leader** and your primary target to beat. Their AI transcription (for Plus subscribers at $9.90/month) accepts YouTube URLs and produces multi-track tabs within minutes. A German review reported it handles heavily distorted guitar as well as clean — successfully transcribing Metallica's "Blackened." It detects vibrato and harmonics but **palm muting is often ignored and slide detection is inconsistent**. Multi-guitar track separation sometimes fails. Their technology is fully proprietary with no known open-source components. Songsterr's biggest moat is their massive existing tab library (1M+ tabs) and established user base.

**Songscription raised $5M** (June 2025, Reach Capital) and has Bumblefoot from Guns N' Roses as advisor, but the product is surprisingly limited. Guitar tab support is labeled "beta" and restricted to **standard tuning only, acoustic guitar only**. MusicRadar's review found rhythm "often shifted an eighth note late" and concluded "humans will be doing all the serious music transcription for the foreseeable future." Their technology uses synthetic training data (sheet music → audio with noise/reverb). At $9.99-$29.99/month, they're expensive for what they deliver.

**Klangio/Guitar2Tabs** has the broadest feature set (alternate tuning support, capo, multiple export formats, new "Rock Mode" for distortion) but **wildly inconsistent accuracy**. Trustpilot reviews range from "amazing" to "completely wrong." Developer-acknowledged limitations. MuseHub reviews: "Every song I tried was completely wrong." Pricing is $5.99-$14.99/month.

| Competitor | Distorted guitar | Drop tunings | GP export | Monthly price | Real accuracy |
|---|---|---|---|---|---|
| **Songsterr** | Excellent | Pitch shift only | Yes | $9.90 | ~8/10 |
| **Songscription** | None (acoustic only) | Standard only | Yes | $9.99-$29.99 | ~5/10 |
| **Klangio** | Beta (Rock Mode) | Yes | Yes | $5.99-$14.99 | ~4-7/10 |
| **Moises** | N/A | N/A | No | $8.33 | Chords only |
| **Prism VST** | Specific algorithm | MIDI only | No | $69 one-time | High (early) |

The market gap is clear: **no tool produces accurate, playable tabs from heavily distorted recordings with technique annotations and drop tuning support.** Even Songsterr misses palm muting and slides. FretWise can win by nailing these specific weaknesses.

---

## Alternate tuning detection is solvable today

Current AMT models have **no explicit tuning awareness** — they output MIDI pitch numbers assuming standard 12-TET at A440Hz. This means Drop D recordings produce correct pitches but wrong string/fret assignments, and very low tunings (Drop B, Drop A) may fall outside trained frequency ranges entirely.

A 2024 paper at ACM DLfM ("Acoustic Classification of Guitar Tunings with Deep Learning") demonstrated that **neural networks can reliably classify guitar tunings from audio**. The practical approach combines pitch histogram analysis (standard tuning open strings produce E2/A2/D3/G3/B3/E4; Drop D shifts E2→D2), CREPE-based F0 estimation during open-string passages, and reference frequency detection for non-A440 recordings.

The recommended implementation is a three-step post-processing chain: (1) detect tuning from the separated guitar stem using pitch distribution analysis, (2) apply global pitch correction if the recording is in a non-A440 reference, (3) feed the corrected tuning parameters to the Fretting-Transformer, which already supports tuning conditioning. The GOAT dataset includes some alternate tunings (Drop-D, half-step down, whole-step down) that can validate this pipeline.

---

## Deployment on Modal: $0.01 per song, 11,000+ transcriptions

Modal is the clear platform choice over Replicate — **A100 80GB costs $2.50/hour on Modal versus ~$11.52/hour on Replicate** (4.6× cheaper). For FretWise's pipeline, a T4 at $0.59/hour provides sufficient VRAM (16GB) to run both Demucs and YourMT3+ inference with room to spare.

The full pipeline processes a 4-minute song in **under 60 seconds** on a T4:

| Stage | Time | GPU needed | Cost |
|---|---|---|---|
| YouTube download (yt-dlp) | 10s | CPU only | ~$0.001 |
| Source separation (Mel-RoFormer) | 35s | T4 GPU | ~$0.006 |
| Transcription (YourMT3+) | 10s | T4 GPU | ~$0.002 |
| MIDI → Guitar Pro | 2s | CPU only | ~$0.000 |
| **Total** | **~57s** | | **~$0.009** |

**$250 buys approximately 11,000-27,000 transcriptions** depending on optimization level, after reserving $50 for development/testing and $30 for container warm-keeping during peak hours. Key optimizations: bake model weights into container images during build, use `@modal.cls()` with `@enter()` for parallel model loading, set `container_idle_timeout=300` during business hours, and use FP16 inference (YourMT3+ reports 36× real-time on Ampere GPUs with FP16).

The recommended architecture is a **single Modal class** running all GPU stages in one container to avoid inter-container overhead. Both Demucs (~80MB weights) and YourMT3+ (~300MB weights) fit comfortably in T4's VRAM simultaneously.

---

## Concrete game plan: 3 phases to beat Songsterr

### Phase 1 — Foundation (Weeks 1-3, ~$50 Modal spend)

Deploy the current pipeline on Modal with immediate upgrades:
1. Replace htdemucs_6s with **Mel-Band RoFormer** guitar-specific checkpoint from MVSep/ZFTurbo
2. Implement **Fretting-Transformer** (T5-small variant) for MIDI→tablature — this is your highest-impact, lowest-effort upgrade, turning naive MIDI→GP conversion into AI-powered playable fretting with tuning conditioning
3. Build the web frontend with **alphaTab** for in-browser GP rendering and playback
4. Accept direct audio uploads; add YouTube URL support via yt-dlp
5. Target: **clean acoustic guitar transcription accuracy matching or exceeding Klangio** (~7/10)

### Phase 2 — Distortion handling (Weeks 4-8, ~$100 Modal spend)

Address the distorted guitar gap:
1. Implement **tone-embedding cross-attention** (TIT architecture) into the transcription model — add a contrastive tone encoder that conditions transcription on the detected amplifier tone
2. Train using **Open-Amp** framework for online amp augmentation during training, combining GOAT DI recordings + GuitarSet + EGDB-PG with hundreds of crowd-sourced amp models
3. Experiment with **distortion recovery** preprocessing (Lee et al.) — if a neural denoiser can produce pseudo-DI from the separated guitar stem, existing models become more accurate
4. Implement **automatic tuning detection** via pitch histogram analysis of the separated guitar stem, feeding detected tuning into Fretting-Transformer conditioning
5. Target: **distorted guitar in full band mix accuracy reaching ~6-7/10**, competitive with Songsterr on standard material

### Phase 3 — Technique detection and polish (Weeks 9-12, ~$100 Modal spend)

Differentiate from all competitors:
1. Implement **technique classification** (TART's MLP-based approach) for hammer-ons, pull-offs, bends, slides, palm mutes — trained on Guitar-TECHS and GOAT datasets
2. Encode detected techniques into GP file output via PyGuitarPro's articulation support
3. Add **multi-guitar track separation** — use the 6-stem model to detect rhythm vs. lead guitar parts
4. Optimize cold starts with Modal memory snapshotting (reduces startup from ~10s to <3s)
5. Target: **first AI transcription tool with reliable palm mute and slide detection** — a gap no competitor fills

### Realistic accuracy expectations

| Scenario | Current (YourMT3+) | After Phase 1 | After Phase 2 | After Phase 3 |
|---|---|---|---|---|
| Clean acoustic solo | ~7/10 | ~8/10 | ~8/10 | ~8.5/10 |
| Clean electric solo | ~6/10 | ~7.5/10 | ~8/10 | ~8.5/10 |
| Distorted electric solo | ~3/10 | ~4/10 | ~6.5/10 | ~7/10 |
| Distorted in full band mix | ~2/10 | ~4/10 | ~5.5/10 | ~6.5/10 |
| Drop tuning (any above) | -1 penalty | -0.5 penalty | No penalty | No penalty |
| Technique detection | None | Basic fretting | Basic fretting | Full (bends, slides, PM) |

---

## The verdict: don't swap models, upgrade the pipeline

**Abandon the MIROS integration.** The confirmed ~0.6% improvement doesn't justify the engineering cost, and the bottleneck isn't the encoder architecture. Instead, invest that effort into three high-impact upgrades that directly address your core weaknesses:

1. **Mel-Band RoFormer** for source separation (drop-in replacement, open weights, dramatically better guitar isolation)
2. **Fretting-Transformer** for MIDI→tablature (highest single-upgrade impact on output quality and playability)
3. **Tone-Informed Transformer conditioning** for distorted guitar (the only approach that principally solves the domain gap rather than working around it)

The field's fundamental limitation — lack of large-scale, diverse, real-world electric guitar data with aligned annotations — means no model will "solve" distorted guitar transcription in the near term. But by combining the best available separation, the best transcription conditioning, and the best fretting assignment, FretWise can assemble a pipeline that exceeds any single competitor's approach. Songsterr's proprietary AI is a black box, but their known weaknesses (palm muting, slides, multi-guitar separation, no alternate tuning support) are all addressable with the techniques outlined above.

The path to winning isn't finding a silver-bullet model. It's building the best pipeline from the best available components — and doing it before Songscription's $5M in funding or Klangio's engineering team gets there first.