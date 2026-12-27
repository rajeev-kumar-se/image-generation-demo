# DDPM from Scratch — in-browser MNIST demo

**Live:** https://rajeev-kumar-se.github.io/image-generation-demo/

A 2.2M-parameter denoising diffusion model (`SimpleUNet`, trained from scratch on
MNIST for 10,000 steps) running **entirely in the browser**. Enter a seed, pick a
sampler, and watch pure Gaussian noise turn into handwritten digits. A separate
0.54M-parameter MNIST CNN then reads each finished 32×32 sample and labels it
with a digit and a confidence.

There is no backend, no container, no GPU bill and nothing to keep warm. The
site is a folder of static files on GitHub Pages; inference happens on the
visitor's machine through [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)
(WebGPU when available, WebAssembly otherwise).

> The generator is **unconditional**: it does not take a digit label. A seed
> gives you the same random digits every time, but you cannot ask it for "a 7".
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
| **DDIM · 50** (default) | 50 | Fast deterministic reverse pass. Mean eval-classifier confidence ≈ 0.889. |
| DDIM · 100 | 100 | Denser timestep spacing; mean confidence ≈ 0.888–0.895. |
| DDPM · 1000 | 1000 | Original ancestral sampler with fresh seeded noise at every step. Mean confidence ≈ 0.924 (closest to the full model). |

Both DDIM variants follow the standard deterministic update, with the
predicted clean image `x̂₀ = (x_t − √(1 − ᾱ_t)·ε) / √ᾱ_t`. `x̂₀` is **not**
clamped between steps (clamping it mid-trajectory visibly destroys samples);
only the final output is clamped to `[0, 1]`. DDPM follows Algorithm 2 from
Ho et al. with zero-based timesteps `999 … 0`; the last step adds no noise.

The same seed, digit count and sampler always reproduce the same pixels and
labels; changing the digit count only changes how many samples are drawn from
the same stream (digit #1 is identical for 1 and 9 digits, since the batch never
mixes samples).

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

### Measured speed (RTX 4070 Laptop, Chrome 159)

| Path | 9 digits, DDIM 50 | 9 digits, DDPM 1000 |
| --- | --- | --- |
| WebGPU | ≈ 0.7–1.6 s | 7.92 s measured |
| WASM, single thread | ≈ 6–8.5 s | ≈ 2 min (estimated in UI) |

Sampling times are measured before the classifier pass; labelling a batch takes
a few milliseconds with the classifier session already loaded. The ETA chips in
the UI are rough linear estimates from these numbers; the first run includes
shader/kernel compilation and is a little slower.

### Model quality

- FID 45.57 ± 0.26 at n = 1000, against a real-vs-real floor of 12.19; uniform
  noise baseline 413.18. Not comparable to published MNIST FID numbers with
  different splits.
- Eval-classifier confidence 0.927 vs 0.969 for real digits.
- Digit-label classifier: `MnistCNN` (Conv 32 → pool → Conv 64 → pool → FC 128 →
  FC 10), 544,522 parameters, 97.85% on the same 2,000 held-out 32×32 MNIST test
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

## Deploying free, forever-ish

This site is published from the public repo
[`rajeev-kumar-se/image-generation-demo`](https://github.com/rajeev-kumar-se/image-generation-demo),
with GitHub Pages serving `main` from the repository root. To redeploy, push to
`main`; Pages rebuilds automatically (usually under a minute). `.nojekyll` is
required so Jekyll does not filter `vendor/`.

### Why static + GitHub Pages, and not a Python demo host?

| Host | Free? | Sleeps / cold starts? | Catch |
| --- | --- | --- | --- |
| **GitHub Pages (this demo)** | Yes, for public repos | **Never** — it is plain static hosting | Soft limits (~100 GB/month bandwidth, 1 GB repo, 1 GB Pages site); not a contractual uptime SLA |
| Hugging Face Spaces (Gradio/Streamlit) | Yes | **Sleeps after 48 h of inactivity** (restarts on next visit) | Needs a write token; GPU hardware is not free; CPU-only Basic tier is slow for diffusion |
| Streamlit Community Cloud | Yes | Sleeps after inactivity; community apps can be paused | Python runtime, resource caps, apps need waking |
| Render / Railway / Fly free tiers | Limited | Free web services spin down or run out of hours | Cold starts of tens of seconds, credit-card verification for some |
| Vercel / Netlify static | Yes | Never | Similar to Pages; hobby bandwidth caps |
| Oracle Cloud Always Free VM | "Always free" | No, if you keep the VM patched | Credit card required; you now own an OS, TLS, a reverse proxy and uptime |
| Cloudflare Pages | Yes | Never | Comparable static hosting; 25 MB per-file limit is fine here |

"Forever" is not something any free tier promises in writing. What static
hosting on GitHub Pages does give you is the closest practical thing: no server
process that can sleep, crash or time out, and the whole app is a handful of
static files that could be re-hosted anywhere static in minutes. If GitHub Pages
ever became unsuitable, copy this folder to Cloudflare Pages or Netlify without
changing a line of code.

Other honest caveats:

- GitHub Pages bandwidth is soft-limited (~100 GB/month). A cold first visit
  costs roughly 18–19 MB, so this is plenty for a demo, not for a viral launch.
- The site needs JavaScript and a reasonably modern browser (WebGPU, or
  WebAssembly with SIMD). With neither, the page shows the loading error panel.
- DNS, GitHub itself and the Google Fonts CDN are third parties outside the
  app's control; fonts fall back to system serif/sans/mono if the CDN is
  unreachable.
