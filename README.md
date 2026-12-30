# DDPM from Scratch — in-browser MNIST demo

**Live:** https://rajeev-kumar-se.github.io/image-generation-demo/

A 2.21M-parameter denoising diffusion model (`SimpleUNet`, trained from scratch on
MNIST for 50,000 steps; the deployed export is the 50k EMA checkpoint, training
seed 1) running **entirely in the browser**. Enter a seed, pick a
sampler, and watch pure Gaussian noise resolve into a requested strip like `9738`
(the default target) — or clear the target for 9 random handwritten digits. A
separate 0.54M-parameter MNIST CNN reads each finished 32×32 sample, labelling it
with a digit and a confidence; in target mode those reads also select the best
candidate for each requested digit.

There is no backend, no container, no GPU bill and nothing to keep warm. The
site is a folder of static files on GitHub Pages; inference happens on the
visitor's machine through [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)
(WebGPU when available, WebAssembly otherwise).

> The diffusion U-Net is **unconditional**: it never receives a digit label, and
> the diffusion steps are never guided. Target mode is **selection after
> sampling**: it draws candidate batches from the same model, runs the CNN over
> each finished batch, and keeps the most confident candidate whose predicted
> digit matches each requested position. In random mode the classifier only
> reads finished tiles and never affects sampling.

---

## What runs where

| Piece | Where it comes from |
| --- | --- |
| Noise predictor `ε_θ(x_t, t)` | `model/ddpm_unet.onnx` (8.85 MB, ONNX opset 17, dynamic batch; exported from the seed-1 50k-step EMA checkpoint) |
| Digit-label classifier | `model/mnist_classifier.onnx` (2.18 MB, 544,522-param MNIST CNN, 97.85% on 2,000 held-out images) |
| Linear β schedule (T = 1000, 1e-4 → 0.02) | computed in `app.js` |
| Reverse samplers (DDIM 50, DDIM 100, DDPM 1000) | `app.js` |
| Seeded Gaussian noise (mulberry32 + Box–Muller) | `app.js` |
| ONNX Runtime Web 1.31.1 | vendored in `vendor/ort/` — no CDN at runtime |
| Fonts | Google Fonts (Instrument Serif, Space Grotesk, JetBrains Mono), with system fallbacks |

Each generation batches its samples into one ONNX call per step
(`x: float32[N,1,32,32]`, `t: int64[N]` → `eps: float32[N,1,32,32]`): `N` is 9
for the random grid, and 32 (WebGPU) or 8 (WebAssembly) per candidate batch in
target mode.

After sampling, the finished (clamped to `[0, 1]`) images are passed once through
the classifier in a batch (`x: float32[N,1,32,32]` →
`logits: float32[N,10]`). Softmax gives the predicted digit and confidence shown
in each tile footer or strip readout. The classifier always runs on CPU/WASM —
it is tiny and has no WebGPU shader-compile cost.

### Target digits (selection, not conditioning)

**Target digits** is prefilled with `9738`; type any 1–8 digits and press
**Generate strip** (or use the random-seed button). Clear the field to switch
back to a 9-digit random grid.

1. The unconditional U-Net samples a batch of finished candidates with the same
   `seed`, schedule and sampler as random mode.
2. The CNN classifies the whole batch and each requested digit position keeps the
   highest-confidence candidate whose predicted digit matches (distinct samples
   for repeated digits, e.g. `0000`).
3. Batches repeat until every position is matched with at least 99% classifier
   confidence, or the search budget is exhausted (WebGPU: 32 candidates per
   batch, up to 4–6 batches depending on repeats; WASM: 8 per batch, up to 8–16).
   If a digit still has no confident match, the demo says which one failed
   instead of showing an unmatched sample.
4. The selected 32×32 samples are cropped to their ink bounding box (pixels
   > 0.12, 1 px margin), baseline-aligned on a 32 px canvas and joined with a 3 px
   gap. The strip readout shows the classifier confidence for each digit.

Changing the target does not require re-training or a conditional model — it only
changes which finished samples are selected. Because candidate batches differ
in size from the 9-digit grid, the same seed produces a different sample sequence
from random mode; reuse seed + target + sampler + runtime to repeat a strip.

### Samplers

| Option | Steps | Notes |
| --- | --- | --- |
| **DDIM · 50** (default) | 50 | Fast deterministic reverse pass. Mean eval-classifier confidence ≈ 0.915. |
| DDIM · 100 | 100 | Finer timestep spacing. Mean confidence ≈ 0.914. |
| DDPM · 1000 | 1000 | Ancestral sampler with fresh noise except at the final step. Mean confidence ≈ 0.941 (FID uses this sampler). |

Confidence means are over 100 samples per sampler using a Python mirror of
`app.js`'s schedules and the eval classifier.

Both DDIM variants follow the standard deterministic update, with the
predicted clean image `x̂₀ = (x_t − √(1 − ᾱ_t)·ε) / √ᾱ_t`. `x̂₀` is **not**
clamped between steps (clamping it mid-trajectory visibly destroys samples);
only the final output is clamped to `[0, 1]`. DDPM follows Algorithm 2 from
Ho et al. with zero-based timesteps `999 … 0`; the last step adds no noise.

For repeatability, keep the seed, sampler, target string (or blank random grid),
mode and runtime fixed. DDPM draws additional noise from one shared random stream
at each reverse step, so changing batch size can change even the first tile.
WebGPU and WebAssembly can also produce slightly different floating-point results.

### Runtime behaviour

- On load, the page fetches the 8.85 MB U-Net and the 2.18 MB classifier in
  parallel (the U-Net download drives the progress readout) and tries a
  **WebGPU** session for the U-Net first. If WebGPU is missing or the adapter
  fails, it silently falls back to the **WebAssembly** session.
- Add `?backend=wasm` to the URL to force the U-Net onto WebAssembly (useful on
  machines with flaky GPU drivers).
- **Target digits** is prefilled with `9738` for a joined strip (1–8 digits);
  clear it to generate a 9-digit random grid. Seed `42`, target `9738`, DDIM 50
  runs automatically on first load. Controls are disabled while a run is in
  progress; the canvas overlays a loading / error panel if a model cannot be
  fetched, with a reload button.
- When random-mode sampling finishes, the classifier runs once over the batch and
  fills in each tile's `reads <digit>` footer with its confidence. In target mode
  the progress bar reports candidate batches and matched positions, then the
  strip canvas, per-digit confidence chips and a candidate-count note replace the
  grid. Each view also has a descriptive `aria-label`.
- GitHub Pages cannot send `Cross-Origin-Opener-Policy` /
  `Cross-Origin-Embedder-Policy`, so `SharedArrayBuffer` is unavailable and the
  WASM runtime runs **single-threaded**. The code still uses multiple threads
  when the page happens to be cross-origin isolated (e.g. a custom host).
- ONNX Runtime's WASM binary (29.5 MB uncompressed, ≈ 7 MB gzipped on GitHub
  Pages) is fetched once per visitor alongside the models and then cached.
  A cold first visit transfers roughly 18–19 MB in total.
- **PNG** downloads the current grid as 256 px nearest-upsampled tiles with a
  label footer (`reads 4 · 99.8%`) on a dark canvas, named
  `ddpm-mnist-seed-<seed>-<count>digits.png`. In target mode it downloads the
  joined strip with a `target <digits> · seed <seed> · min conf <value>` footer,
  named `ddpm-mnist-seed-<seed>-target-<target>.png`.

### Model quality

Evaluated on the deployed checkpoint (`checkpoints/long/seed1_ema_step50000.pt`,
50k-step EMA weights, training seed 1):

- Full 1,000-step DDPM evaluation (not the default DDIM preview): **FID 21.10 ± 0.39**
  at n = 1000 across three sampling seeds. Real-vs-real baseline 12.19; uniform noise
  baseline 413.18. At n = 5000: FID 11.54 (floor 9.85). Not comparable to published
  MNIST FID numbers with different splits or sample counts.
- **KID** 0.0085 ± 0.0003 at n = 1000 (floor −0.0001); 0.0086 at n = 5000
  (floor 0.0047).
- **Precision / recall** 0.477 / 0.503 at n = 1000 against a 0.573 / 0.640
  real-vs-real floor; 0.375 / 0.397 at n = 5000 against 0.549 / 0.411
  (the earlier 10k-step model scored 0.113 / 0.135). Across EMA checkpoints
  (mean across three sampling seeds at n = 1000): precision 0.037 → 0.258 → 0.461
  and recall 0.113 → 0.270 → 0.503 from 10k to 25k to 50k.
- **Denoising loss by timestep** Mean ε-MSE over 50 timesteps (64 test images × 4
  paired noise draws): 0.0261 → 0.0195 → 0.0146 from 10k to 25k to 50k; the 50k
  checkpoint is lower than 10k at all 50 timesteps. Loss is highest near t = 1
  (almost clean) and lowest near t = 1000 (almost pure noise), reflecting signal
  masking rather than undertraining.
- **Digit-histogram TV distance** 0.062 at n = 1000 and 0.039 at n = 5000;
  all ten digits are generated at 8.0–11.6% each (1s: 11.6% vs 12.7% real).
  Across checkpoints, digit-1 share is 2.2% → 10.4% → 11.6% (12.7% real), TV
  distance 0.230 → 0.080 → 0.062, and mean confidence 0.913 → 0.945 → 0.953
  (0.969 real) for 10k → 25k → 50k.
- Eval-classifier confidence 0.953 vs 0.969 for real digits.
- **TSTR** (CNN trained on 5,000 pseudo-labelled generated digits, tested on real
  MNIST): 96.09% ± 0.07 vs 96.29% ± 0.12 for an equal-budget real baseline and
  98.27% for the 60k-image pretrained classifier.
- **C2ST** (real-vs-generated classifier, 15 epochs, 2,500/2,500 train/test):
  79.72% ± 14.38 across 3 seeds (99.28 / 74.74 / 65.14) vs 73.73% ± 0.34 for the
  real-vs-real control. The control is not 50%, so treat the check as
  inconclusive rather than a headline.
- **Memorization check**: nearest-neighbour L2 to the 60k training set has median
  5.04 vs 5.01 for real test images (min 1.20 vs real min 1.28) — no copies.
  Eight example pairs (generated sample vs nearest training image) span
  d = 1.67–7.31.
- Digit-label classifier: `MnistCNN` (Conv 32 → pool → Conv 64 → pool → FC 128 →
  FC 10), 544,522 parameters, 97.85% on 2,000 held-out 32×32 MNIST test
  images. It never conditions or guides diffusion steps; in random mode it only
  reads finished samples, and in target mode it selects among finished candidates.
- SimpleUNet: 3 down / 3 up blocks, Conv3×3 · BatchNorm · ReLU, sinusoidal
  timestep embedding → 2-layer MLP → per-block bias, 2,212,481 parameters.
- Training: 50,000 steps · batch 256 · 500-step warmup + cosine Adam 3e-4 → 1e-5 ·
  EMA 0.9999 · ε-MSE · 74.5 min on a Kaggle Tesla T4 (~11.2 steps/s). The earlier
  10k-step model scored FID 45.57 ± 0.26.
- The trajectory strip's final frame (a seed-1234 DDPM sample) is read as a 3
  by the classifier at 99.99% confidence. The same CPU run is charted at six
  timesteps (999, 900, 750, 500, 250, 0), with both the noisy state `x_t` and
  the clean-image guess `x̂₀` in chart 22.

### Charts and architecture

The **How it works** section ([`#how`](./index.html#how)) also contains a
layer-by-layer `SimpleUNet` diagram ([`#architecture`](./index.html#architecture))
drawn from `unet_simple.py`: bar height is feature-map size H (32×32 → 4×4),
bar width is proportional to channels C, and the timestep embedding, skip
concat, pooling and upsampling paths are labelled.

The **Charts** section ([`#charts`](./index.html#charts)) embeds 22 PNGs in
`assets/charts/`, generated by `utils/plots_long.py` in the training repo from
`eval_long/metrics_long_seed1_50k.json`, `eval_long/progression.json`,
`eval_long/per_timestep_long_seed1.json`,
`eval_long/digit_hist_progression_seed1.json`,
`eval_long/nearest_neighbor_pairs_seed1.json`,
`eval_long/trajectory_seed1_50k_seed1234.json` (+ `.npz`) and
`eval_long/kaggle_logs/train_log_seed1.json`. The extra artifacts are written
by `utils/make_extra_evidence_seed1.py`.

| Group | Files |
| --- | --- |
| Training telemetry | `01-training-loss`, `02-learning-rate`, `03-training-throughput`, `04-loss-vs-fid` |
| Quality progression & floor | `05-fid-progression`, `06-kid-progression`, `07-fid-vs-n`, `08-precision-recall`, `18-per-timestep-mse`, `19-precision-recall-progression` |
| Failure modes & validation | `09-digit-histogram`, `10-classifier-confidence`, `11-nearest-neighbor`, `12-tstr`, `13-c2st`, `20-digit-balance-progression`, `21-nearest-neighbor-pairs` |
| Samples & forward process | `14-sample-progression`, `15-sample-grid`, `16-real-vs-generated`, `17-noise-schedule`, `22-reverse-trajectory` |

---

## Repository layout

```
.
├─ index.html                 single-page app
├─ styles.css                 warm editorial theme, responsive + reduced-motion
├─ app.js                     schedules, RNG, DDIM/DDPM loops, target selection, classifier, UI, PNG export
├─ favicon.svg
├─ .nojekyll                  keep vendor/ and assets/ untouched by Jekyll
├─ model/
│  ├─ ddpm_unet.onnx          8.85 MB, opset 17, dynamic batch
│  └─ mnist_classifier.onnx   2.18 MB, opset 17, dynamic batch
├─ vendor/ort/                ONNX Runtime Web 1.31.1 (ort.all.min.js + wasm)
├─ assets/
│  ├─ strip-t999.png … strip-t0.png   32×32 frames from one real DDPM pass
│  ├─ charts/                 22 evaluation & telemetry PNGs (01-training-loss … 22-reverse-trajectory)
│  └─ og-card.png             1200×630 social card
└─ README.md
```

## Run locally

From this directory:

```powershell
python -m http.server 8017 --bind 127.0.0.1
```

Then open http://127.0.0.1:8017/ — or force the CPU path with
http://127.0.0.1:8017/?backend=wasm.

Any static file server works; nothing here needs headers, rewrites or a build
step. Opening `index.html` via `file://` will not work because the model fetch
and runtime workers need HTTP.

---

## Deployment

GitHub Pages serves the root of the main branch. Push to main to redeploy.
The page needs JavaScript and WebAssembly SIMD support. WebGPU is optional.
Timing estimates vary by device. The first visit also downloads the runtime
and the model files. Google Fonts has system font fallbacks.

[DDPM paper](https://arxiv.org/abs/2006.11239)
