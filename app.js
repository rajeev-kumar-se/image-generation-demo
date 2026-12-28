/*
 * DDPM from Scratch · in-browser inference
 * ---------------------------------------------------------------------------
 * The 2.2M-parameter SimpleUNet (unet_simple.py) is exported to ONNX with a
 * dynamic batch axis. Everything else — the linear-beta schedule, the DDIM /
 * DDPM reverse passes, seeded Gaussian noise, clamping and PNG export — runs
 * here, client-side, through ONNX Runtime Web (WebGPU or WASM).
 */
(() => {
  "use strict";

  // ── constants ────────────────────────────────────────────────────────────
  const T = 1000;
  const SIDE = 32;
  const PIXELS = SIDE * SIDE;
  const MAX_SEED = 999_999_999;
  const MODEL_URL = "./model/ddpm_unet.onnx";
  const CLASSIFIER_URL = "./model/mnist_classifier.onnx";
  const ORT_DIR = new URL("./vendor/ort/", document.baseURI).href;

  const SAMPLERS = {
    ddim50: { kind: "ddim", steps: 50, short: "DDIM · 50" },
    ddim100: { kind: "ddim", steps: 100, short: "DDIM · 100" },
    ddpm1000: { kind: "ddpm", steps: 1000, short: "DDPM · 1000" },
  };

  // ── diffusion schedule (T = 1000, linear beta 1e-4 → 0.02) ───────────────
  const beta = new Float64Array(T);
  const alpha = new Float64Array(T);
  const alphaBar = new Float64Array(T);
  const sqrtAlpha = new Float64Array(T);
  const sqrtBeta = new Float64Array(T);
  const sqrtAlphaBar = new Float64Array(T);
  const sqrtOneMinusAlphaBar = new Float64Array(T);

  {
    let cumulative = 1;
    for (let i = 0; i < T; i++) {
      // fround mirrors torch.linspace(..., dtype=float32) for beta.
      const b = Math.fround(1e-4 + (0.02 - 1e-4) * (i / (T - 1)));
      const a = 1 - b;
      cumulative *= a;
      beta[i] = b;
      alpha[i] = a;
      alphaBar[i] = cumulative;
      sqrtAlpha[i] = Math.sqrt(a);
      sqrtBeta[i] = Math.sqrt(b);
      sqrtAlphaBar[i] = Math.sqrt(cumulative);
      sqrtOneMinusAlphaBar[i] = Math.sqrt(1 - cumulative);
    }
  }

  // 0-based timesteps, matching diffusion_models.sampling()'s model(x, t - 1).
  const ddimCache = new Map();
  function ddimSequence(steps) {
    if (ddimCache.has(steps)) return ddimCache.get(steps);
    const seq = [];
    for (let i = 0; i < steps; i++) {
      const t = Math.round(999 - (i * 999) / (steps - 1));
      if (seq.length === 0 || seq[seq.length - 1] !== t) seq.push(t);
    }
    ddimCache.set(steps, seq);
    return seq;
  }

  // ── seeded RNG (mulberry32 + Box–Muller) ─────────────────────────────────
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeGaussian(rng) {
    let spare = null;
    return function gaussian() {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      let u = 0;
      while (u === 0) u = rng();
      const v = rng();
      const radius = Math.sqrt(-2 * Math.log(u));
      spare = radius * Math.sin(2 * Math.PI * v);
      return radius * Math.cos(2 * Math.PI * v);
    };
  }

  // ── DOM ──────────────────────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);
  const els = {
    form: $("controls-form"),
    seed: $("seed"),
    randomSeed: $("random-seed"),
    countRow: $("count-row"),
    countBtns: Array.from(document.querySelectorAll(".count-btn")),
    samplerInputs: Array.from(document.querySelectorAll('input[name="sampler"]')),
    etas: Array.from(document.querySelectorAll("[data-eta]")),
    etaBasis: $("eta-basis"),
    generate: $("generate"),
    generateLabel: $("generate-label"),
    runtimeDot: $("runtime-dot"),
    runtimeStatus: $("runtime-status"),
    badgeSeed: $("badge-seed"),
    badgeSampler: $("badge-sampler"),
    grid: $("digit-grid"),
    overlay: $("stage-overlay"),
    overlayTitle: $("overlay-title"),
    overlaySub: $("overlay-sub"),
    progress: $("progress"),
    progressFill: $("progress-fill"),
    progressLabel: $("progress-label"),
    progressPct: $("progress-pct"),
    download: $("download"),
  };

  const state = {
    session: null,
    classifier: null,
    backend: null, // "webgpu" | "wasm"
    loading: true,
    generating: false,
    count: 9,
    sampler: "ddim50",
    tiles: [],
    lastDigits: null,
    lastLabels: null,
    lastMeta: null,
  };

  // ── canvas grid ──────────────────────────────────────────────────────────
  function buildGrid(count) {
    els.grid.innerHTML = "";
    els.grid.classList.toggle("is-single", count === 1);
    els.grid.style.gridTemplateColumns = count === 1 ? "1fr" : "repeat(3, minmax(0, 1fr))";
    els.grid.setAttribute("aria-label", `${count} digit${count === 1 ? "" : "s"} waiting to be generated`);
    state.tiles = [];

    for (let i = 0; i < count; i++) {
      const tile = document.createElement("div");
      tile.className = "digit-tile is-empty";

      const screen = document.createElement("div");
      screen.className = "tile-screen";

      const canvas = document.createElement("canvas");
      canvas.width = SIDE;
      canvas.height = SIDE;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `Digit ${i + 1} placeholder`);

      const tag = document.createElement("span");
      tag.className = "tile-tag";
      tag.setAttribute("aria-hidden", "true");
      tag.textContent = String(i + 1).padStart(2, "0");

      screen.append(canvas, tag);

      const read = document.createElement("div");
      read.className = "tile-read";
      read.setAttribute("aria-hidden", "true");

      const readMain = document.createElement("span");
      readMain.className = "tile-read-main";
      const prefix = document.createElement("span");
      prefix.className = "tile-read-prefix";
      prefix.textContent = "reads";
      const digitEl = document.createElement("span");
      digitEl.className = "tile-read-digit";
      digitEl.textContent = "–";
      readMain.append(prefix, digitEl);

      const confEl = document.createElement("span");
      confEl.className = "tile-read-conf";
      confEl.textContent = "";
      read.append(readMain, confEl);

      tile.append(screen, read);
      els.grid.append(tile);

      const ctx = canvas.getContext("2d");
      state.tiles.push({ tile, canvas, ctx, image: ctx.createImageData(SIDE, SIDE), digitEl, confEl });
    }
  }

  function drawGrid(data, count, reveal) {
    for (let n = 0; n < count; n++) {
      const entry = state.tiles[n];
      if (!entry) continue;
      if (reveal) entry.tile.classList.remove("is-empty");
      const pixels = entry.image.data;
      const offset = n * PIXELS;
      for (let i = 0; i < PIXELS; i++) {
        let value = data[offset + i];
        if (value < 0) value = 0;
        else if (value > 1) value = 1;
        const gray = (value * 255 + 0.5) | 0;
        const j = i << 2;
        pixels[j] = gray;
        pixels[j + 1] = gray;
        pixels[j + 2] = gray;
        pixels[j + 3] = 255;
      }
      entry.ctx.putImageData(entry.image, 0, 0);
    }
  }

  // ── UI helpers ───────────────────────────────────────────────────────────
  const backendName = (backend) => (backend === "webgpu" ? "WebGPU" : "CPU · WASM");

  function setRuntime(kind, text) {
    els.runtimeDot.className = `runtime-dot is-${kind}`;
    els.runtimeStatus.textContent = text;
  }

  function setProgress(fraction, label, detail) {
    const f = Math.max(0, Math.min(1, fraction));
    const pct = Math.round(f * 100);
    els.progressFill.style.transform = `scaleX(${f})`;
    els.progressPct.textContent = `${pct}%`;
    els.progress.setAttribute("aria-valuenow", String(pct));
    if (label !== undefined) els.progressLabel.textContent = label;
    els.progress.setAttribute("aria-valuetext", detail || `${pct}% · ${els.progressLabel.textContent}`);
  }

  function setOverlay(visible, title, sub, isError = false) {
    if (title !== undefined) els.overlayTitle.textContent = title;
    if (sub !== undefined) els.overlaySub.textContent = sub;
    els.overlaySub.classList.toggle("is-error", isError);
    els.overlay.classList.toggle("is-hidden", !visible);
    if (visible) {
      els.overlay.style.display = "flex";
    }
  }

  function showOverlayError(title, sub) {
    setOverlay(true, title, sub, true);
    const ring = els.overlay.querySelector(".loader-ring");
    if (ring) ring.style.display = "none";
    let retry = $("overlay-retry");
    if (!retry) {
      retry = document.createElement("button");
      retry.id = "overlay-retry";
      retry.type = "button";
      retry.className = "retry-btn";
      retry.textContent = "Reload page";
      retry.addEventListener("click", () => window.location.reload());
      els.overlay.append(retry);
    }
  }

  function updateBadges(seed, samplerId) {
    els.badgeSeed.textContent = `seed ${seed ?? "—"}`;
    els.badgeSampler.textContent = SAMPLERS[samplerId].short;
  }

  function setControlsDisabled(disabled) {
    els.seed.disabled = disabled;
    els.randomSeed.disabled = disabled;
    els.countBtns.forEach((btn) => { btn.disabled = disabled; });
    els.samplerInputs.forEach((input) => { input.disabled = disabled; });
  }

  function syncGenerateButton() {
    const busy = state.generating;
    const la = state.loading;
    els.generate.disabled = la || busy || !state.session;
    els.generate.classList.toggle("is-generating", busy);
    if (la) els.generateLabel.textContent = "Loading model…";
    else if (busy) els.generateLabel.textContent = "Denoising…";
    else if (!state.session) els.generateLabel.textContent = "Model unavailable";
    else els.generateLabel.textContent = "Generate digits";
  }

  function updateDownloadButton() {
    els.download.disabled = state.generating || !state.lastDigits;
  }

  function readyStatusText() {
    return `Ready · ${backendName(state.backend)}`;
  }

  function resetRuntimeReady() {
    setRuntime("ready", readyStatusText());
  }

  // ── ETAs ─────────────────────────────────────────────────────────────────
  function estimateSeconds(samplerId, backend, n) {
    const sampler = SAMPLERS[samplerId];
    const steps = sampler.kind === "ddim" ? ddimSequence(sampler.steps).length : T;
    // Rough per-step cost from local measurements (batch N, one forward each).
    const perStep = backend === "webgpu" ? 0.004 + 0.00032 * n : 0.004 + 0.0125 * n;
    return steps * perStep + 0.3;
  }

  function formatSeconds(seconds) {
    if (seconds < 10) return `${seconds.toFixed(1)} s`;
    if (seconds < 60) return `${Math.round(seconds)} s`;
    const minutes = seconds / 60;
    return `${minutes < 10 ? minutes.toFixed(1) : Math.round(minutes)} min`;
  }

  function updateEtas() {
    const backend = state.backend;
    for (const el of els.etas) {
      const id = el.dataset.eta;
      if (!backend) {
        el.textContent = "—";
        el.classList.remove("is-slow");
        continue;
      }
      const seconds = estimateSeconds(id, backend, state.count);
      el.textContent = `~${formatSeconds(seconds)}`;
      el.classList.toggle("is-slow", seconds > 20);
      el.title = `Rough estimate for ${state.count} digit${state.count === 1 ? "" : "s"} on ${backendName(backend)}`;
    }
    if (!backend) {
      els.etaBasis.textContent = "Estimates load with the model.";
    } else {
      els.etaBasis.textContent = `Rough estimates for ${state.count} digit${state.count === 1 ? "" : "s"} on ${backendName(backend)}. First run is a little slower.`;
    }
  }

  // ── seeds ────────────────────────────────────────────────────────────────
  function randomSeedValue() {
    if (window.crypto && window.crypto.getRandomValues) {
      const buf = new Uint32Array(1);
      window.crypto.getRandomValues(buf);
      return buf[0] % 1_000_000;
    }
    return Math.floor(Math.random() * 1_000_000);
  }

  function readSeedInput() {
    const digits = els.seed.value.replace(/\D+/g, "").slice(0, 9);
    if (!digits) return null;
    return Math.min(MAX_SEED, parseInt(digits, 10));
  }

  function resolveSeed() {
    let seed = readSeedInput();
    if (seed === null) {
      seed = randomSeedValue();
      els.seed.value = String(seed);
    } else {
      els.seed.value = String(seed);
    }
    return seed;
  }

  // ── ONNX inference ───────────────────────────────────────────────────────
  async function predict(x, count, timestep) {
    const xTensor = new ort.Tensor("float32", x, [count, 1, SIDE, SIDE]);
    const tData = new BigInt64Array(count);
    tData.fill(BigInt(timestep));
    const tTensor = new ort.Tensor("int64", tData, [count]);
    const outputs = await state.session.run({ x: xTensor, t: tTensor });
    return outputs.eps.data;
  }

  function formatConfidence(confidence) {
    return `${(confidence * 100).toFixed(1)}%`;
  }

  // The classifier only reads finished samples: one tiny CNN pass per batch.
  async function classify(x, count) {
    if (!state.classifier) throw new Error("Digit classifier is not loaded");
    const input = new ort.Tensor("float32", x, [count, 1, SIDE, SIDE]);
    const outputs = await state.classifier.run({ x: input });
    const logits = outputs.logits.data;
    const results = [];
    for (let n = 0; n < count; n++) {
      const offset = n * 10;
      let best = 0;
      let bestValue = logits[offset];
      for (let k = 1; k < 10; k++) {
        const value = logits[offset + k];
        if (value > bestValue) {
          bestValue = value;
          best = k;
        }
      }
      let sum = 0;
      for (let k = 0; k < 10; k++) sum += Math.exp(logits[offset + k] - bestValue);
      results.push({ digit: best, confidence: 1 / sum });
    }
    return results;
  }

  async function fetchModelBytes(url, onProgress = () => {}) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Model request failed: HTTP ${response.status}`);
    const total = response.headers.has("content-encoding") ? 0 : Number(response.headers.get("content-length")) || 0;
    if (!response.body || typeof response.body.getReader !== "function") {
      return new Uint8Array(await response.arrayBuffer());
    }
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      if (total > 0) onProgress(Math.min(1, loaded / total));
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    return bytes;
  }

  async function createSession(modelBytes) {
    const forced = (new URLSearchParams(window.location.search).get("backend") || "").toLowerCase();
    const gpuWanted = forced !== "wasm" && forced !== "cpu" && "gpu" in navigator && navigator.gpu;

    if (gpuWanted) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error("No WebGPU adapter available");
        setOverlay(true, "Compiling for WebGPU…", "First run builds the GPU kernels; later runs are faster.");
        const session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        return { session, backend: "webgpu" };
      } catch (error) {
        console.warn("WebGPU was unavailable; falling back to WebAssembly.", error);
      }
    }

    setOverlay(true, "Starting the CPU runtime…", "WebAssembly + SIMD. The first load compiles the runtime.");
    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return { session, backend: "wasm" };
  }

  // ── generation ───────────────────────────────────────────────────────────
  async function generate() {
    if (!state.session || state.generating || state.loading) return;

    const samplerId = state.sampler;
    const sampler = SAMPLERS[samplerId];
    const count = state.count;
    const seed = resolveSeed();

    state.generating = true;
    state.lastDigits = null;
    state.lastLabels = null;
    updateDownloadButton();
    setControlsDisabled(true);
    syncGenerateButton();
    setRuntime("busy", `Sampling · ${count} digit${count === 1 ? "" : "s"} · ${backendName(state.backend)}`);
    buildGrid(count);
    updateBadges(seed, samplerId);
    setOverlay(false);
    setProgress(0, "Starting from pure noise", "0% · starting from pure noise");

    const seq = sampler.kind === "ddim" ? ddimSequence(sampler.steps) : null;
    const totalSteps = seq ? seq.length : T;

    // One seeded stream drives the initial noise and (for DDPM) every z draw.
    const rng = mulberry32(seed);
    const gauss = makeGaussian(rng);
    const x = new Float32Array(count * PIXELS);
    for (let i = 0; i < x.length; i++) x[i] = gauss();

    // Let the browser paint the empty grid + busy button before the first run.
    await new Promise((resolve) => requestAnimationFrame(() => resolve()));
    drawGrid(x, count, true);

    const started = performance.now();
    let lastPaint = 0;
    let lastYield = started;
    let completed = 0;

    const advance = async (label) => {
      completed += 1;
      const now = performance.now();
      const fraction = completed / totalSteps;
      setProgress(fraction, label);
      if (now - lastPaint > 36 || completed === totalSteps) {
        drawGrid(x, count, true);
        lastPaint = now;
      }
      if (now - lastYield > 48 || completed === totalSteps) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
    };

    try {
      if (sampler.kind === "ddim") {
        for (let k = 0; k < seq.length; k++) {
          const t = seq[k];
          const eps = await predict(x, count, t);
          const s0 = sqrtAlphaBar[t];
          const s1 = sqrtOneMinusAlphaBar[t];

          if (k === seq.length - 1) {
            // Final x0 prediction at t = 0.
            for (let i = 0; i < x.length; i++) {
              x[i] = (x[i] - s1 * eps[i]) / s0;
            }
          } else {
            const next = seq[k + 1];
            const sp0 = sqrtAlphaBar[next];
            const sp1 = sqrtOneMinusAlphaBar[next];
            for (let i = 0; i < x.length; i++) {
              const x0 = (x[i] - s1 * eps[i]) / s0;
              x[i] = sp0 * x0 + sp1 * eps[i];
            }
          }
          await advance(`Denoising · step ${k + 1} / ${seq.length}`);
        }
      } else {
        // Ancestral DDPM sampler, zero-based t = 999 … 0.
        for (let t = T - 1; t >= 0; t--) {
          const eps = await predict(x, count, t);
          const a = alpha[t];
          const invSqrtA = 1 / sqrtAlpha[t];
          const noiseCoeff = (1 - a) / sqrtOneMinusAlphaBar[t];
          const sigma = sqrtBeta[t];

          if (t > 0) {
            for (let i = 0; i < x.length; i++) {
              x[i] = invSqrtA * (x[i] - noiseCoeff * eps[i]) + sigma * gauss();
            }
          } else {
            for (let i = 0; i < x.length; i++) {
              x[i] = invSqrtA * (x[i] - noiseCoeff * eps[i]);
            }
          }
          await advance(`Denoising · step ${T - t} / ${T}`);
        }
      }

      for (let i = 0; i < x.length; i++) {
        x[i] = x[i] < 0 ? 0 : x[i] > 1 ? 1 : x[i];
      }
      drawGrid(x, count, true);

      const elapsed = (performance.now() - started) / 1000;
      state.lastDigits = new Float32Array(x);
      state.lastLabels = null;
      state.lastMeta = { seed, samplerId, count, backend: state.backend, seconds: elapsed };

      setProgress(1, "Reading each digit…", "100% · classifying with the MNIST CNN");
      let labels = null;
      try {
        labels = await classify(x, count);
        state.lastLabels = labels;
      } catch (error) {
        console.error("Digit classification failed:", error);
      }

      state.tiles.forEach((entry, index) => {
        const label = labels ? labels[index] : null;
        if (label) {
          const pct = formatConfidence(label.confidence);
          entry.digitEl.textContent = String(label.digit);
          entry.confEl.textContent = pct;
          entry.tile.classList.add("has-label");
          entry.canvas.setAttribute("aria-label", `Generated digit ${index + 1} for seed ${seed}: classifier reads ${label.digit} with ${pct} confidence`);
        } else {
          entry.canvas.setAttribute("aria-label", `Generated digit ${index + 1} for seed ${seed}`);
        }
      });
      const readList = labels ? labels.map((label) => label.digit).join(", ") : "";
      els.grid.setAttribute("aria-label", labels
        ? `${count} generated handwritten digit${count === 1 ? "" : "s"} for seed ${seed}; classifier reads ${readList}`
        : `${count} generated handwritten digit${count === 1 ? "" : "s"} for seed ${seed}`);

      state.generating = false;
      setControlsDisabled(false);
      updateDownloadButton();
      syncGenerateButton();
      resetRuntimeReady();

      const timeLabel = elapsed < 10 ? `${elapsed.toFixed(2)} s` : `${elapsed.toFixed(1)} s`;
      const doneLabel = `Done · ${count} digit${count === 1 ? "" : "s"} in ${timeLabel}`;
      setProgress(1, doneLabel, `100% · ${doneLabel}`);
    } catch (error) {
      console.error("Generation failed:", error);
      state.generating = false;
      setControlsDisabled(false);
      updateDownloadButton();
      syncGenerateButton();
      setRuntime("error", "Generation failed");
      showOverlayError("Generation failed", "Something went wrong while sampling. Check the console, then try again.");
    }
  }

  // ── PNG export ───────────────────────────────────────────────────────────
  function downloadPng() {
    if (!state.lastDigits) return;
    const meta = state.lastMeta || { seed: "", count: state.count };
    const count = state.lastMeta ? meta.count : state.count;
    const cols = count === 1 ? 1 : 3;
    const rows = Math.ceil(count / cols);
    const tile = 256;
    const labelH = 56;
    const cellH = tile + labelH;
    const gap = 16;
    const pad = 28;

    const canvas = document.createElement("canvas");
    canvas.width = cols * tile + (cols - 1) * gap + pad * 2;
    canvas.height = rows * cellH + (rows - 1) * gap + pad * 2;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;

    const source = document.createElement("canvas");
    source.width = SIDE;
    source.height = SIDE;
    const sctx = source.getContext("2d");
    const image = sctx.createImageData(SIDE, SIDE);

    for (let n = 0; n < count; n++) {
      const pixels = image.data;
      const offset = n * PIXELS;
      for (let i = 0; i < PIXELS; i++) {
        let value = state.lastDigits[offset + i];
        if (value < 0) value = 0;
        else if (value > 1) value = 1;
        const gray = (value * 255 + 0.5) | 0;
        const j = i << 2;
        pixels[j] = gray;
        pixels[j + 1] = gray;
        pixels[j + 2] = gray;
        pixels[j + 3] = 255;
      }
      sctx.putImageData(image, 0, 0);
      const col = n % cols;
      const row = Math.floor(n / cols);
      const x0 = pad + col * (tile + gap);
      const y0 = pad + row * (cellH + gap);
      ctx.drawImage(source, x0, y0, tile, tile);

      // Footer with the classifier's read of this sample.
      ctx.fillStyle = "#12151d";
      ctx.fillRect(x0, y0 + tile, tile, labelH);
      ctx.strokeStyle = "#2b303b";
      ctx.lineWidth = 2;
      ctx.strokeRect(x0 + 1, y0 + 1, tile - 2, cellH - 2);
      ctx.beginPath();
      ctx.moveTo(x0, y0 + tile);
      ctx.lineTo(x0 + tile, y0 + tile);
      ctx.stroke();

      const label = state.lastLabels && state.lastLabels[n];
      const midY = y0 + tile + labelH / 2 + 1;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = "#8f97a5";
      ctx.font = '500 14px "JetBrains Mono", Consolas, monospace';
      ctx.fillText("reads", x0 + 16, midY);
      ctx.fillStyle = "#ff8b66";
      ctx.font = '700 34px "JetBrains Mono", Consolas, monospace';
      ctx.fillText(label ? String(label.digit) : "–", x0 + 78, midY);
      if (label) {
        ctx.fillStyle = "#c8cdd6";
        ctx.font = '500 17px "JetBrains Mono", Consolas, monospace';
        ctx.textAlign = "right";
        ctx.fillText(formatConfidence(label.confidence), x0 + tile - 16, midY);
      }
    }

    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `ddpm-mnist-seed-${meta.seed}-${count}digits.png`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    }, "image/png");
  }

  // ── stage reset on count / sampler changes ───────────────────────────────
  function resetStage() {
    if (state.generating) return;
    state.lastDigits = null;
    state.lastLabels = null;
    state.lastMeta = null;
    buildGrid(state.count);
    updateDownloadButton();
    updateBadges(readSeedInput(), state.sampler);
    setOverlay(false);
    setProgress(0, state.session ? "Ready to generate" : "Waiting for model");
    if (state.session) resetRuntimeReady();
  }

  function selectCount(next) {
    if (state.generating || next === state.count) return;
    state.count = next;
    els.countBtns.forEach((btn) => {
      const active = Number(btn.dataset.count) === next;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    updateEtas();
    resetStage();
  }

  function selectSampler(next) {
    if (state.generating || !SAMPLERS[next] || next === state.sampler) return;
    state.sampler = next;
    resetStage();
  }

  // ── events ───────────────────────────────────────────────────────────────
  function bindEvents() {
    els.form.addEventListener("submit", (event) => {
      event.preventDefault();
      generate();
    });

    els.seed.addEventListener("input", () => {
      const cleaned = els.seed.value.replace(/\D+/g, "").slice(0, 9);
      if (cleaned !== els.seed.value) els.seed.value = cleaned;
    });
    els.seed.addEventListener("blur", () => {
      const seed = readSeedInput();
      if (seed !== null && els.seed.value !== String(seed)) els.seed.value = String(seed);
    });

    els.randomSeed.addEventListener("click", () => {
      if (state.generating) return;
      els.seed.value = String(randomSeedValue());
      if (state.session && !state.loading) generate();
    });

    els.countRow.addEventListener("click", (event) => {
      const btn = event.target.closest(".count-btn");
      if (btn) selectCount(Number(btn.dataset.count));
    });

    els.samplerInputs.forEach((input) => {
      input.addEventListener("change", () => {
        if (input.checked) selectSampler(input.value);
      });
    });

    els.download.addEventListener("click", downloadPng);

    // Keep keyboard-typed seeds from getting stuck on leading zeroes.
    els.seed.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        generate();
      }
    });
  }

  // ── boot ─────────────────────────────────────────────────────────────────
  async function boot() {
    buildGrid(state.count);
    bindEvents();
    updateBadges(readSeedInput(), state.sampler);
    setProgress(0, "Waiting for model");
    setRuntime("loading", "Loading models · 0%");
    syncGenerateButton();

    try {
      if (typeof ort === "undefined") throw new Error("ONNX Runtime Web failed to load");
      ort.env.wasm.wasmPaths = ORT_DIR;
      ort.env.wasm.numThreads = window.crossOriginIsolated
        ? Math.min(4, navigator.hardwareConcurrency || 2)
        : 1;
      ort.env.logLevel = "error";
      try {
        ort.env.webgpu.powerPreference = "high-performance";
      } catch (_) { /* older builds without the webgpu env block */ }

      setOverlay(true, "Downloading the models…", "U-Net 8.85 MB + digit reader 2.18 MB · runtime downloaded separately");
      const classifierPromise = fetchModelBytes(CLASSIFIER_URL);
      const modelPromise = fetchModelBytes(MODEL_URL, (fraction) => {
        if (!state.loading) return;
        const pct = Math.round(fraction * 100);
        els.overlayTitle.textContent = `Downloading the models… ${pct}%`;
        els.overlaySub.textContent = "U-Net 8.85 MB + digit reader 2.18 MB · runtime downloaded separately";
        setRuntime("loading", `Loading models · ${pct}%`);
      });
      const [modelBytes, classifierBytes] = await Promise.all([modelPromise, classifierPromise]);

      const { session, backend } = await createSession(modelBytes);
      const classifier = await ort.InferenceSession.create(classifierBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      state.session = session;
      state.classifier = classifier;
      state.backend = backend;
      state.loading = false;

      setOverlay(false);
      updateEtas();
      syncGenerateButton();
      resetRuntimeReady();
      setProgress(1, "Model ready");
      // Small pause so "Ready" is readable before the automatic first run.
      await new Promise((resolve) => setTimeout(resolve, 120));
      await generate();
    } catch (error) {
      console.error("Models failed to load:", error);
      state.loading = false;
      state.session = null;
      state.classifier = null;
      syncGenerateButton();
      setRuntime("error", "Models failed to load");
      showOverlayError("Couldn’t load the models", "Check your connection, then reload this page. The U-Net (8.85 MB) and digit reader (2.18 MB) load from the same static site.");
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})();
