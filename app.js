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
  const TARGET_MAX = 8;
  const TARGET_MIN_CONFIDENCE = 0.99;
  const TARGET_STRIP_GAP = 3;
  const TARGET_STRIP_PAD = 4;
  const TARGET_VIEW_SCALE = 9;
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
    target: $("target"),
    targetHint: $("target-hint"),
    samplerInputs: Array.from(document.querySelectorAll('input[name="sampler"]')),
    etas: Array.from(document.querySelectorAll("[data-eta]")),
    etaBasis: $("eta-basis"),
    generate: $("generate"),
    generateLabel: $("generate-label"),
    runtimeDot: $("runtime-dot"),
    runtimeStatus: $("runtime-status"),
    badgeSeed: $("badge-seed"),
    badgeTarget: $("badge-target"),
    badgeSampler: $("badge-sampler"),
    stageDim: $("stage-dim"),
    grid: $("digit-grid"),
    targetStage: $("target-stage"),
    targetFrame: $("target-frame"),
    targetCanvas: $("target-canvas"),
    targetEmpty: $("target-empty"),
    targetChips: $("target-chips"),
    targetMeta: $("target-meta"),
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
    target: "",
    tiles: [],
    stripChips: [],
    lastDigits: null,
    lastLabels: null,
    lastMeta: null,
    lastMode: "grid",
    lastStrip: null,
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

  // ── target strip helpers ─────────────────────────────────────────────────
  function readTargetInput() {
    return els.target.value.replace(/\D+/g, "").slice(0, TARGET_MAX);
  }

  function paintCanvas(canvas, width, height, pixels) {
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(width, height);
    const out = image.data;
    for (let i = 0; i < width * height; i++) {
      let value = pixels[i];
      if (value < 0) value = 0;
      else if (value > 1) value = 1;
      const gray = (value * 255 + 0.5) | 0;
      const j = i << 2;
      out[j] = gray;
      out[j + 1] = gray;
      out[j + 2] = gray;
      out[j + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }

  function cropBounds(data) {
    let minX = SIDE;
    let minY = SIDE;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < SIDE; y++) {
      for (let x = 0; x < SIDE; x++) {
        if (data[y * SIDE + x] > 0.12) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < 0) return { x0: 0, y0: 0, w: SIDE, h: SIDE };
    const x0 = Math.max(0, minX - 1);
    const y0 = Math.max(0, minY - 1);
    const x1 = Math.min(SIDE - 1, maxX + 1);
    const y1 = Math.min(SIDE - 1, maxY + 1);
    return { x0, y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
  }

  // Crop each 32x32 sample to its ink bounds, align on a shared baseline and
  // join into one strip with a small fixed gap.
  function composeStrip(dataList) {
    const H = SIDE;
    const crops = dataList.map((data) => ({ data, ...cropBounds(data) }));
    const width = TARGET_STRIP_PAD * 2
      + crops.reduce((sum, crop) => sum + crop.w, 0)
      + TARGET_STRIP_GAP * Math.max(0, crops.length - 1);
    const pixels = new Float32Array(width * H);
    let cursor = TARGET_STRIP_PAD;
    for (const crop of crops) {
      const top = Math.max(0, H - 2 - crop.h);
      for (let yy = 0; yy < crop.h && top + yy < H; yy++) {
        const srcRow = (crop.y0 + yy) * SIDE + crop.x0;
        const dstRow = (top + yy) * width + cursor;
        for (let xx = 0; xx < crop.w; xx++) {
          pixels[dstRow + xx] = crop.data[srcRow + xx];
        }
      }
      cursor += crop.w + TARGET_STRIP_GAP;
    }
    return { width, height: H, pixels };
  }

  function targetConfig(backend, target) {
    let maxRepeat = 1;
    const counts = new Array(10).fill(0);
    for (const ch of target) {
      const digit = ch.charCodeAt(0) - 48;
      counts[digit] += 1;
      if (counts[digit] > maxRepeat) maxRepeat = counts[digit];
    }
    if (backend === "webgpu") {
      return { batch: 32, maxBatches: Math.min(8, Math.max(4, Math.ceil(maxRepeat / 2) + 2)) };
    }
    return { batch: 8, maxBatches: Math.min(16, Math.max(8, maxRepeat * 2 + 4)) };
  }

  function setStageMode(mode) {
    const targetMode = mode === "target";
    els.targetStage.hidden = !targetMode;
    els.grid.hidden = targetMode;
    els.stageDim.textContent = targetMode ? "joined strip" : "32 × 32 px";
  }

  function buildTargetChips(target) {
    els.targetChips.innerHTML = "";
    state.stripChips = [];
    for (const ch of target) {
      const chip = document.createElement("span");
      chip.className = "target-chip is-pending";
      const digit = document.createElement("span");
      digit.className = "target-chip-digit";
      digit.textContent = ch;
      const conf = document.createElement("span");
      conf.className = "target-chip-conf";
      conf.textContent = "…";
      chip.append(digit, conf);
      els.targetChips.append(chip);
      state.stripChips.push({ chip, conf });
    }
  }

  function updateTargetChips(selection) {
    selection.forEach((entry, index) => {
      const slot = state.stripChips[index];
      if (!slot) return;
      if (entry) {
        slot.chip.classList.remove("is-pending", "is-missing");
        slot.chip.classList.add("is-found");
        slot.conf.textContent = formatConfidence(entry.confidence);
      } else {
        slot.chip.classList.remove("is-found", "is-missing");
        slot.chip.classList.add("is-pending");
        slot.conf.textContent = "…";
      }
    });
  }

  function prepareTargetStage(target, searching = false) {
    setStageMode("target");
    els.targetStage.classList.remove("has-image", "is-missing");
    els.targetCanvas.width = 1;
    els.targetCanvas.height = SIDE;
    els.targetCanvas.style.width = "";
    els.targetCanvas.setAttribute("aria-label", `Requested digit strip for ${target}`);
    const spaced = target.split("").join(" · ");
    els.targetEmpty.textContent = searching
      ? `Sampling candidates for ${spaced}…`
      : `Press Generate to draw ${spaced}`;
    buildTargetChips(target);
    els.targetMeta.textContent = "";
  }

  function selectTargetEntries(target, pools) {
    const used = new Array(10).fill(0);
    return Array.from(target, (ch) => {
      const digit = ch.charCodeAt(0) - 48;
      const entry = pools[digit][used[digit]];
      used[digit] += 1;
      return entry || null;
    });
  }

  function showTargetResult(strip) {
    const composed = composeStrip(strip.dataList);
    paintCanvas(els.targetCanvas, composed.width, composed.height, composed.pixels);
    els.targetCanvas.style.width = `min(100%, ${composed.width * TARGET_VIEW_SCALE}px)`;
    els.targetStage.classList.add("has-image");
    els.targetStage.classList.remove("is-missing");
    const reads = strip.labels.map((label) => label.digit).join(", ");
    const confs = strip.labels.map((label) => formatConfidence(label.confidence)).join(", ");
    els.targetCanvas.setAttribute("aria-label", `Generated digit strip for seed ${strip.seed}: requested ${strip.target}; classifier reads ${reads} with confidences ${confs}`);
    updateTargetChips(strip.dataList.map((data, index) => ({ data, confidence: strip.labels[index].confidence })));
    const lowest = Math.min(...strip.labels.map((label) => label.confidence));
    els.targetMeta.textContent = `Selected from ${strip.candidates} candidate${strip.candidates === 1 ? "" : "s"} · lowest confidence ${formatConfidence(lowest)}`;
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
    const activeTarget = state.target || "";
    els.badgeTarget.hidden = !activeTarget;
    if (activeTarget) els.badgeTarget.textContent = `target ${activeTarget}`;
  }

  function setControlsDisabled(disabled) {
    els.seed.disabled = disabled;
    els.randomSeed.disabled = disabled;
    els.target.disabled = disabled;
    els.samplerInputs.forEach((input) => { input.disabled = disabled; });
  }

  function syncGenerateButton() {
    const busy = state.generating;
    const la = state.loading;
    const targetMode = Boolean(state.target);
    els.generate.disabled = la || busy || !state.session;
    els.generate.classList.toggle("is-generating", busy);
    if (la) els.generateLabel.textContent = "Loading model…";
    else if (busy) els.generateLabel.textContent = targetMode ? "Matching digits…" : "Denoising…";
    else if (!state.session) els.generateLabel.textContent = "Model unavailable";
    else els.generateLabel.textContent = targetMode ? "Generate strip" : "Generate digits";
  }

  function hasDownloadableResult() {
    if (state.lastMode === "target") return Boolean(state.lastStrip);
    return Boolean(state.lastDigits);
  }

  function updateDownloadButton() {
    els.download.disabled = state.generating || !hasDownloadableResult();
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
    const perStep = backend === "webgpu" ? 0.0035 + 0.0001 * n : 0.004 + 0.0068 * n;
    const overhead = backend === "webgpu" ? 0.18 : 0.3;
    return steps * perStep + overhead;
  }

  function formatSeconds(seconds) {
    if (seconds < 10) return `${seconds.toFixed(1)} s`;
    if (seconds < 60) return `${Math.round(seconds)} s`;
    const minutes = seconds / 60;
    return `${minutes < 10 ? minutes.toFixed(1) : Math.round(minutes)} min`;
  }

  function updateEtas() {
    const backend = state.backend;
    const targetMode = Boolean(state.target);
    const batch = targetMode ? targetConfig(backend, state.target).batch : state.count;
    for (const el of els.etas) {
      const id = el.dataset.eta;
      if (!backend) {
        el.textContent = "—";
        el.classList.remove("is-slow");
        continue;
      }
      const seconds = estimateSeconds(id, backend, batch);
      el.textContent = `~${formatSeconds(seconds)}`;
      el.classList.toggle("is-slow", seconds > 20);
      el.title = targetMode
        ? `Rough estimate per ${batch}-candidate batch on ${backendName(backend)}; target mode repeats batches until every digit is matched`
        : `Rough estimate for ${state.count} digit${state.count === 1 ? "" : "s"} on ${backendName(backend)}`;
    }
    if (!backend) {
      els.etaBasis.textContent = "Estimates load with the model.";
    } else if (targetMode) {
      const seconds = estimateSeconds(state.sampler, backend, batch);
      els.etaBasis.textContent = `Target mode samples ${batch}-candidate batches on ${backendName(backend)} (~${formatSeconds(seconds)} each) until every digit is matched.`;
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
    if (confidence >= 0.99995) return ">99.99%";
    return `${(confidence * 100).toFixed(2)}%`;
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
  async function sampleBatch(x, count, sampler, gauss, onStep) {
    if (sampler.kind === "ddim") {
      const seq = ddimSequence(sampler.steps);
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
        await onStep(k + 1, seq.length, `Denoising · step ${k + 1} / ${seq.length}`);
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
        const completed = T - t;
        await onStep(completed, T, `Denoising · step ${completed} / ${T}`);
      }
    }
    for (let i = 0; i < x.length; i++) {
      x[i] = x[i] < 0 ? 0 : x[i] > 1 ? 1 : x[i];
    }
  }

  async function generate() {
    if (!state.session || state.generating || state.loading) return;
    const target = readTargetInput();
    if (target) {
      await generateTarget(target);
      return;
    }

    const samplerId = state.sampler;
    const sampler = SAMPLERS[samplerId];
    const count = state.count;
    const seed = resolveSeed();

    state.generating = true;
    state.lastMode = "grid";
    state.lastDigits = null;
    state.lastLabels = null;
    state.lastStrip = null;
    updateDownloadButton();
    setControlsDisabled(true);
    syncGenerateButton();
    setRuntime("busy", `Sampling · ${count} digit${count === 1 ? "" : "s"} · ${backendName(state.backend)}`);
    setStageMode("grid");
    buildGrid(count);
    updateBadges(seed, samplerId);
    setOverlay(false);
    setProgress(0, "Starting from pure noise", "0% · starting from pure noise");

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

    const advance = async (completed, total, label) => {
      const now = performance.now();
      const fraction = completed / total;
      setProgress(fraction, label);
      if (now - lastPaint > 36 || completed === total) {
        drawGrid(x, count, true);
        lastPaint = now;
      }
      if (now - lastYield > 48 || completed === total) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
    };

    try {
      await sampleBatch(x, count, sampler, gauss, advance);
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

  async function generateTarget(target) {
    const samplerId = state.sampler;
    const sampler = SAMPLERS[samplerId];
    const seed = resolveSeed();
    const length = target.length;
    const counts = new Array(10).fill(0);
    for (const ch of target) counts[ch.charCodeAt(0) - 48] += 1;
    const { batch: batchSize, maxBatches } = targetConfig(state.backend, target);

    state.generating = true;
    state.lastMode = "target";
    state.lastDigits = null;
    state.lastLabels = null;
    state.lastStrip = null;
    updateDownloadButton();
    setControlsDisabled(true);
    syncGenerateButton();
    setRuntime("busy", `Matching ${target} · sampling candidates · ${backendName(state.backend)}`);
    updateBadges(seed, samplerId);
    prepareTargetStage(target, true);
    setOverlay(false);
    setProgress(0, `Sampling candidates for ${target}`);

    const seq = sampler.kind === "ddim" ? ddimSequence(sampler.steps) : null;
    const totalSteps = seq ? seq.length : T;
    const rng = mulberry32(seed);
    const gauss = makeGaussian(rng);
    const pools = Array.from({ length: 10 }, () => []);
    const started = performance.now();
    let batchesDone = 0;
    let readCount = 0;
    let selection = null;
    let lastYield = started;

    const advance = async (batch, completed, label) => {
      const now = performance.now();
      const fraction = ((batch - 1) + completed / totalSteps) / maxBatches;
      setProgress(fraction, label);
      if (now - lastYield > 48 || completed === totalSteps) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
    };

    try {
      for (let batch = 1; batch <= maxBatches; batch++) {
        const x = new Float32Array(batchSize * PIXELS);
        for (let i = 0; i < x.length; i++) x[i] = gauss();
        await new Promise((resolve) => requestAnimationFrame(() => resolve()));

        await sampleBatch(x, batchSize, sampler, gauss, async (completed, total) => {
          await advance(batch, completed, `Batch ${batch} of up to ${maxBatches} · denoising ${completed} / ${total}`);
        });

        const labels = await classify(x, batchSize);
        batchesDone = batch;
        readCount += batchSize;
        for (let n = 0; n < batchSize; n++) {
          const label = labels[n];
          if (counts[label.digit] === 0) continue;
          const entry = {
            confidence: label.confidence,
            data: x.slice(n * PIXELS, (n + 1) * PIXELS),
          };
          const pool = pools[label.digit];
          pool.push(entry);
          pool.sort((a, b) => b.confidence - a.confidence);
          if (pool.length > counts[label.digit]) pool.length = counts[label.digit];
        }

        selection = selectTargetEntries(target, pools);
        const found = selection.filter(Boolean).length;
        updateTargetChips(selection);
        els.targetStage.classList.remove("has-image");
        els.targetMeta.textContent = `Batch ${batch} of up to ${maxBatches} · ${readCount} candidates read · ${found} / ${length} digits matched`;
        const filled = found === length;
        const minConfidence = filled ? Math.min(...selection.map((entry) => entry.confidence)) : 0;
        if (filled && minConfidence >= TARGET_MIN_CONFIDENCE) break;
        if (batch < maxBatches) await new Promise((resolve) => setTimeout(resolve, 0));
      }

      selection = selection || new Array(length).fill(null);
      const confident = selection.map((entry) => Boolean(entry) && entry.confidence >= TARGET_MIN_CONFIDENCE);
      const confidentCount = confident.filter(Boolean).length;
      if (confidentCount < length) {
        const missingDigits = [];
        selection.forEach((entry, index) => {
          if (confident[index]) return;
          const slot = state.stripChips[index];
          if (slot) {
            slot.chip.classList.remove("is-pending", "is-found");
            slot.chip.classList.add("is-missing");
            slot.conf.textContent = entry ? formatConfidence(entry.confidence) : "not found";
          }
          const ch = target[index];
          if (!missingDigits.includes(ch)) missingDigits.push(ch);
        });
        const elapsed = (performance.now() - started) / 1000;
        state.generating = false;
        setControlsDisabled(false);
        updateDownloadButton();
        syncGenerateButton();
        setRuntime("error", `No confident match for ${missingDigits.join(", ")}`);
        els.targetStage.classList.remove("has-image");
        els.targetStage.classList.add("is-missing");
        els.targetEmpty.textContent = `No confident match for ${target.split("").join(" · ")}`;
        els.targetMeta.textContent = `No confident match for ${missingDigits.join(", ")} in ${readCount} candidates. Try another seed.`;
        const label = `Done · ${confidentCount} / ${length} matched in ${formatSeconds(elapsed)} — try another seed`;
        setProgress(1, label, `100% · ${label}`);
        return;
      }

      const elapsed = (performance.now() - started) / 1000;
      const strip = {
        target,
        dataList: selection.map((entry) => entry.data),
        labels: Array.from(target, (ch, index) => ({ digit: Number(ch), confidence: selection[index].confidence })),
        seed,
        samplerId,
        backend: state.backend,
        seconds: elapsed,
        candidates: readCount,
        batches: batchesDone,
      };
      state.lastStrip = strip;
      state.lastMeta = { seed, samplerId, target, backend: state.backend, seconds: elapsed, candidates: readCount };
      showTargetResult(strip);

      const timeLabel = elapsed < 10 ? `${elapsed.toFixed(2)} s` : `${elapsed.toFixed(1)} s`;
      const doneLabel = `Done · ${target} matched from ${readCount} candidates in ${timeLabel}`;
      state.generating = false;
      setControlsDisabled(false);
      updateDownloadButton();
      syncGenerateButton();
      resetRuntimeReady();
      setProgress(1, doneLabel, `100% · ${doneLabel}`);
    } catch (error) {
      console.error("Target generation failed:", error);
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
    if (state.lastMode === "target") {
      if (state.lastStrip) downloadStripPng(state.lastStrip);
      return;
    }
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

  function downloadStripPng(strip) {
    const composed = composeStrip(strip.dataList);
    const scale = Math.max(6, Math.min(20, Math.floor(1200 / composed.width)));
    const stripW = composed.width * scale;
    const stripH = composed.height * scale;
    const footerH = 56;
    const pad = 28;
    const cardW = stripW;
    const cardH = stripH + footerH;
    const canvas = document.createElement("canvas");
    canvas.width = cardW + pad * 2;
    canvas.height = cardH + pad * 2;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;

    const source = document.createElement("canvas");
    paintCanvas(source, composed.width, composed.height, composed.pixels);

    ctx.fillStyle = "#050609";
    ctx.fillRect(pad, pad, cardW, stripH);
    ctx.drawImage(source, pad, pad, stripW, stripH);

    ctx.fillStyle = "#12151d";
    ctx.fillRect(pad, pad + stripH, cardW, footerH);
    ctx.strokeStyle = "#2b303b";
    ctx.lineWidth = 2;
    ctx.strokeRect(pad + 1, pad + 1, cardW - 2, cardH - 2);
    ctx.beginPath();
    ctx.moveTo(pad, pad + stripH);
    ctx.lineTo(pad + cardW, pad + stripH);
    ctx.stroke();

    const midY = pad + stripH + footerH / 2 + 1;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = "#8f97a5";
    ctx.font = '500 14px "JetBrains Mono", Consolas, monospace';
    ctx.fillText("target", pad + 18, midY);
    ctx.fillStyle = "#ff8b66";
    ctx.font = '700 30px "JetBrains Mono", Consolas, monospace';
    ctx.fillText(strip.target, pad + 84, midY);
    const lowest = Math.min(...strip.labels.map((label) => label.confidence));
    ctx.fillStyle = "#c8cdd6";
    ctx.font = '500 15px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "right";
    ctx.fillText(`seed ${strip.seed} · min conf ${formatConfidence(lowest)}`, pad + cardW - 18, midY);

    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `ddpm-mnist-seed-${strip.seed}-target-${strip.target}.png`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    }, "image/png");
  }

  // ── stage reset on sampler / target changes ──────────────────────────────
  function syncTargetMode() {
    const target = readTargetInput();
    state.target = target;
    if (els.target.value !== target) els.target.value = target;
    els.targetHint.textContent = target
      ? "Candidate batches are sampled from the unconditional U-Net; the CNN keeps its most confident match per digit."
      : "Target is blank — Generate makes 9 random digits.";
    updateEtas();
    syncGenerateButton();
    if (!state.generating) resetStage();
  }

  function resetStage() {
    if (state.generating) return;
    state.lastDigits = null;
    state.lastLabels = null;
    state.lastMeta = null;
    state.lastStrip = null;
    state.lastMode = state.target ? "target" : "grid";
    updateDownloadButton();
    updateBadges(readSeedInput(), state.sampler);
    if (!state.loading) setOverlay(false);
    if (state.target) {
      prepareTargetStage(state.target);
    } else {
      setStageMode("grid");
      buildGrid(state.count);
    }
    setProgress(0, state.session ? "Ready to generate" : "Waiting for model");
    if (state.session) resetRuntimeReady();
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

    els.target.addEventListener("input", () => {
      const cleaned = els.target.value.replace(/\D+/g, "").slice(0, TARGET_MAX);
      if (cleaned !== els.target.value) els.target.value = cleaned;
      syncTargetMode();
    });

    els.randomSeed.addEventListener("click", () => {
      if (state.generating) return;
      els.seed.value = String(randomSeedValue());
      if (state.session && !state.loading) generate();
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
    bindEvents();
    state.target = readTargetInput();
    syncTargetMode();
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
