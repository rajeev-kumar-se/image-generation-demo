# DDPM from Scratch — in-browser MNIST demo

**Live:** https://rajeev-kumar-se.github.io/image-generation-demo/

A 2.21M-parameter denoising diffusion model (`SimpleUNet`, trained from scratch on
MNIST for 10,000 steps) running **entirely in the browser**. Enter a seed, pick a
sampler, and watch pure Gaussian noise turn into handwritten digits. A separate
0.54M-parameter MNIST CNN then reads each finished 32×32 sample and labels it
with a digit and a confidence.

There is no backend, no container, no GPU bill and nothing to keep warm. The
site is a folder of static files on GitHub Pages; inference happens on the
visitor's machine through [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)
(WebGPU when available, WebAssembly otherwise).

> The generator is **unconditional**: it does not take a digit label. You can
> set the random seed, but you cannot request a particular digit.
> The `reads N` footer on each tile is what the classifier predicts for the
> finished image — it never feeds back into sampling.

---

## What runs where

| Piece | Where it comes from |
| --- | --- |
| Noise predictor `ε_θ(x_t, t)` | `model/ddpm_unet.onnx` (8.85 MB, ONNX opset 17, dynamic batch) |
| Digit-label classifier | `model/mnist_classifier.onnx` (2.18 MB, 544,522-param MNIST CNN, 97.85% on 2,000 held-out images) |
| Linear β schedule (T = 1000, 1e-4 → 0.02) | computed in `app.js` |
| Reverse samplers (DDIM 50, DDIM 100, DDPM 1000) | `app.js` |
| Seeded Gaussian noise (mulberry32 + Box–Muller) | `app.js` |
| ONNX Runtime Web 1.31.1 | vendored in `vendor/ort/` — no CDN at runtime |
| Fonts | Google Fonts (Instrument Serif, Space Grotesk, JetBrains Mono), with system fallbacks |

Each generation batches all N digits into one ONNX call per step
(`x: float32[N,1,32,32]`, `t: int64[N]` → `eps: float32[N,1,32,32]`).

After sampling, the finished (clamped to `[0, 1]`) tiles are passed once through
the classifier in a single batch (`x: float32[N,1,32,32]` →
`logits: float32[N,10]`). Softmax gives the predicted digit and confidence shown
in each tile footer. The classifier always runs on CPU/WASM — it is tiny and has
no WebGPU shader-compile cost.

### Samplers

| Option | Steps | Notes |
| --- | --- | --- |
| **DDIM · 50** (default) | 50 | Fast deterministic reverse pass. |
| DDIM · 100 | 100 | Finer timestep spacing. |
| DDPM · 1000 | 1000 | Ancestral sampler with fresh noise except at the final step. |

Both DDIM variants follow the standard deterministic update, with the
predicted clean image `x̂₀ = (x_t − √(1 − ᾱ_t)·ε) / √ᾱ_t`. `x̂₀` is **not**
clamped between steps (clamping it mid-trajectory visibly destroys samples);
only the final output is clamped to `[0, 1]`. DDPM follows Algorithm 2 from
Ho et al. with zero-based timesteps `999 … 0`; the last step adds no noise.

For repeatability, keep the seed, sampler, digit count and runtime fixed.
DDPM draws additional noise from one shared random stream at each reverse
step, so changing batch size can change even the first tile. WebGPU and
WebAssembly can also produce slightly different floating-point results.

### Runtime behaviour

- On load, the page fetches the 8.85 MB U-Net and the 2.18 MB classifier in
  parallel (the U-Net download drives the progress readout) and tries a
  **WebGPU** session for the U-Net first. If WebGPU is missing or the adapter
  fails, it silently falls back to the **WebAssembly** session.
- Add `?backend=wasm` to the URL to force the U-Net onto WebAssembly (useful on
  machines with flaky GPU drivers).
- Digit counts are **1 / 3 / 6 / 9**. Seed `42`, 9 digits, DDIM 50 runs
  automatically on first load. Controls are disabled while a run is in progress;
  the empty grid overlays a loading / error panel if a model cannot be fetched,
  with a reload button.
- When sampling finishes, the classifier runs once over the batch and fills in
  each tile's `reads <digit>` footer with its confidence. Each footer is also
  written into the downloaded PNG, and the canvas `aria-label`s read out the
  predicted digit and confidence.
- GitHub Pages cannot send `Cross-Origin-Opener-Policy` /
  `Cross-Origin-Embedder-Policy`, so `SharedArrayBuffer` is unavailable and the
  WASM runtime runs **single-threaded**. The code still uses multiple threads
  when the page happens to be cross-origin isolated (e.g. a custom host).
- ONNX Runtime's WASM binary (29.5 MB uncompressed, ≈ 7 MB gzipped on GitHub
  Pages) is fetched once per visitor alongside the models and then cached.
  A cold first visit transfers roughly 18–19 MB in total.
- **PNG** downloads the current grid as 256 px nearest-upsampled tiles with a
  label footer (`reads 4 · 99.8%`) on a dark canvas, named
  `ddpm-mnist-seed-<seed>-<count>digits.png`.

### Model quality

- Full 1,000-step DDPM evaluation (not the default DDIM preview): FID
  45.57 ± 0.26 across three sampling seeds, 1,000 images per set.
  Real-vs-real baseline 12.19. Uniform noise baseline 413.18. Not comparable to published MNIST FID numbers with
  different splits.
- Eval-classifier confidence 0.927 vs 0.969 for real digits.
- Digit-label classifier: `MnistCNN` (Conv 32 → pool → Conv 64 → pool → FC 128 →
  FC 10), 544,522 parameters, 97.85% on 2,000 held-out 32×32 MNIST test
  images. It only reads finished samples; it has no influence on generation.
- SimpleUNet: 3 down / 3 up blocks, Conv3×3 · BatchNorm · ReLU, sinusoidal
  timestep embedding → 2-layer MLP → per-block bias, 2,212,481 parameters.
- Training: 10,000 steps · batch 256 · Adam 3e-4 · 11.4 minutes · ε-MSE.
- The trajectory strip's final frame (a seed-1234 DDPM sample) is read as a 2
  by the classifier at 99% confidence.

---

## Repository layout

```
.
├─ index.html                 single-page app
├─ styles.css                 warm editorial theme, responsive + reduced-motion
├─ app.js                     schedules, RNG, DDIM/DDPM loops, classifier, UI, PNG export
├─ favicon.svg
├─ .nojekyll                  keep vendor/ and assets/ untouched by Jekyll
├─ model/
│  ├─ ddpm_unet.onnx          8.85 MB, opset 17, dynamic batch
│  └─ mnist_classifier.onnx   2.18 MB, opset 17, dynamic batch
├─ vendor/ort/                ONNX Runtime Web 1.31.1 (ort.all.min.js + wasm)
├─ assets/
│  ├─ strip-t999.png … strip-t0.png   32×32 frames from one real DDPM pass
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
