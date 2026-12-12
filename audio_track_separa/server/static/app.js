/* audio_track_separa - frontend logic (vanilla JS, no build step) */
(() => {
  "use strict";

  const STEM_LABELS = {
    vocals: "人声",
    instrumental: "伴奏",
    drums: "鼓组",
    bass: "贝斯",
    other: "其他乐器",
    piano: "钢琴",
    guitar: "吉他",
    lead_vocals: "主唱",
    backing_vocals: "和声",
    mix: "原曲",
  };
  const STEM_COLORS = {
    vocals: ["#7c5cff", "#22d3ee"],
    instrumental: ["#22d3ee", "#3ddc97"],
    drums: ["#ffb454", "#ff6b81"],
    bass: ["#a78bfa", "#7c5cff"],
    other: ["#3ddc97", "#22d3ee"],
    mix: ["#64748b", "#94a3b8"],
  };
  const STATUS_TEXT = {
    queued: "排队中", running: "处理中", done: "完成", failed: "失败", cancelled: "已取消",
  };

  const $ = (id) => document.getElementById(id);
  const state = {
    system: null,
    upload: null,          // {path, name, info}
    stems: ["vocals", "instrumental"],
    engine: "auto",
    model: "",
    preset: "high",
    jobId: null,
    job: null,
    pollTimer: null,
    audio: null,           // {ctx, master, players:{}, order:[]}
    playing: false,
    loop: false,
    ab: "stems",
    currentTime: 0,
    duration: 0,
    raf: 0,
  };

  /* ------------------------------------------------------------------ */
  /* helpers                                                             */
  /* ------------------------------------------------------------------ */
  function toast(msg, isError) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.toggle("err", !!isError);
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 3600);
  }

  function fmtTime(sec) {
    if (!isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  async function api(path, options) {
    const res = await fetch(path, options);
    let data = null;
    try { data = await res.json(); } catch (_) { /* non json */ }
    if (!res.ok) {
      const msg = (data && data.error) || `请求失败 (${res.status})`;
      throw new Error(msg);
    }
    return data;
  }

  /* ------------------------------------------------------------------ */
  /* boot                                                                */
  /* ------------------------------------------------------------------ */
  async function boot() {
    try {
      const data = await api("/api/system");
      state.system = data;
      $("version").textContent = "v" + data.version;
      renderSystemBadges(data);
      renderEngineSelect(data);
      renderEnsembleOptions(data);
      renderPresetOptions(data);
      if (data.system && data.system.device) {
        const device = data.system.device;
        const label = device.device === "cuda" ? `GPU · ${device.cuda_name || "CUDA"}`
          : device.device === "mps" ? "GPU · Apple MPS"
          : device.device === "directml" ? "GPU · DirectML" : "CPU";
        $("deviceBadge").innerHTML = `<span class="dot"></span>${label}`;
      }
      if (!data.system.has_ffmpeg) {
        toast("未检测到 ffmpeg：非 WAV 格式可能无法解码/导出", true);
      }
    } catch (err) {
      toast("无法连接本地服务: " + err.message, true);
    }
    loadHistory();
  }

  function renderSystemBadges(data) {
    const ready = (data.engines || []).filter((e) => e.available).map((e) => e.name);
    const aiReady = ready.filter((n) => n !== "classical");
    const badge = $("engineBadge");
    badge.innerHTML = aiReady.length
      ? `<span class="dot"></span>AI 引擎就绪 · ${aiReady.length}`
      : `<span class="dot warn"></span>仅经典 DSP（未安装 AI 运行时）`;
    badge.title = ready.length ? "可用引擎: " + ready.join(", ") : "无可用引擎";
  }

  function renderEngineSelect(data) {
    const sel = $("engineSelect");
    sel.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "auto";
    auto.textContent = "自动（优先最佳可用模型）";
    sel.appendChild(auto);

    (data.engines || []).forEach((eng) => {
      const opt = document.createElement("option");
      opt.value = eng.name;
      opt.textContent = `${eng.label}${eng.available ? "" : "（不可用）"}`;
      opt.disabled = !eng.available;
      sel.appendChild(opt);
    });
    sel.value = "auto";
    sel.addEventListener("change", () => {
      state.engine = sel.value;
      renderModelSelect();
    });
    renderModelSelect();
  }

  function renderModelSelect() {
    const sel = $("modelSelect");
    const data = state.system;
    sel.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "自动选择模型";
    sel.appendChild(autoOpt);

    let models = (data.models || []);
    if (state.engine !== "auto") models = models.filter((m) => m.engine === state.engine);
    models.sort((a, b) => (b.sdr?.vocals || 0) - (a.sdr?.vocals || 0));
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      const sdr = m.sdr && m.sdr.vocals ? ` · 人声SDR ${m.sdr.vocals}` : "";
      opt.textContent = `${m.friendly_name}${sdr}${m.available ? "" : "（不可用）"}`;
      opt.disabled = !m.available;
      sel.appendChild(opt);
    });
    sel.onchange = () => (state.model = sel.value);
    state.model = "";

    const note = $("modelNote");
    const chosen = models.find((m) => m.id === sel.value);
    if (state.engine === "auto") {
      note.textContent = "自动模式会优先使用已安装的最强 AI 模型，否则回退到内置经典 DSP 引擎。";
    } else if (chosen) {
      note.textContent = chosen.notes || "";
    } else {
      const eng = (data.engines || []).find((e) => e.name === state.engine);
      note.textContent = eng ? (eng.available ? "" : "该引擎不可用: " + eng.reason) : "";
    }
  }

  function renderPresetOptions() {
    document.querySelectorAll("#presetSeg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#presetSeg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.preset = btn.dataset.preset;
      });
    });
    document.querySelectorAll("#stemMode .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#stemMode .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.stems = btn.dataset.stems.split(",");
      });
    });
    document.querySelectorAll(".ab .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".ab .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ab = btn.dataset.ab;
        applyMixer();
      });
    });
  }

  function renderEnsembleOptions(data) {
    const algo = $("ensembleAlgo");
    algo.innerHTML = "";
    (data.ensemble_algorithms || []).forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      algo.appendChild(opt);
    });
    algo.value = "avg_wave";

    const list = $("ensembleModels");
    list.innerHTML = "";
    (data.models || []).filter((m) => m.available).forEach((m) => {
      const opt = document.createElement("option");
      opt.value = `${m.engine}::${m.id}`;
      opt.textContent = `${m.friendly_name} (${m.arch})`;
      list.appendChild(opt);
    });
    if (!list.children.length) {
      const opt = document.createElement("option");
      opt.textContent = "（未安装可用的 AI 模型）";
      opt.disabled = true;
      list.appendChild(opt);
    }
  }

  /* ------------------------------------------------------------------ */
  /* upload                                                             */
  /* ------------------------------------------------------------------ */
  function setupUpload() {
    const dz = $("dropzone");
    const input = $("fileInput");
    $("pickBtn").addEventListener("click", (e) => { e.stopPropagation(); input.click(); });
    dz.addEventListener("click", () => input.click());
    $("replaceBtn").addEventListener("click", () => input.click());

    ["dragenter", "dragover"].forEach((ev) =>
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length) uploadFile(files[0]);
    });
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) uploadFile(input.files[0]);
      input.value = "";
    });
  }

  function uploadFile(file) {
    const prog = $("uploadProgress");
    const bar = $("uploadBar");
    prog.classList.remove("hidden");
    bar.style.width = "0%";
    $("uploadText").textContent = `上传中… ${file.name}`;

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/upload?name=${encodeURIComponent(file.name)}`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) bar.style.width = Math.round((e.loaded / e.total) * 100) + "%";
    };
    xhr.onload = () => {
      prog.classList.add("hidden");
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status >= 200 && xhr.status < 300 && data && data.ok) {
        state.upload = data;
        showFileInfo(data);
        toast("文件已就绪");
      } else {
        toast((data && data.error) || "上传失败", true);
      }
    };
    xhr.onerror = () => { prog.classList.add("hidden"); toast("上传失败（网络错误）", true); };
    xhr.send(file);
  }

  function showFileInfo(data) {
    $("dropzone").classList.add("hidden");
    $("fileInfo").classList.remove("hidden");
    $("fiName").textContent = data.name;
    const info = data.info || {};
    const parts = [];
    if (info.duration) parts.push(fmtTime(info.duration));
    if (info.sample_rate) parts.push(`${info.sample_rate} Hz`);
    if (info.channels) parts.push(`${info.channels} 声道`);
    if (info.codec) parts.push(info.codec);
    parts.push(`${(data.size / 1048576).toFixed(1)} MB`);
    $("fiMeta").textContent = parts.join(" · ");
    $("startBtn").disabled = false;
  }

  /* ------------------------------------------------------------------ */
  /* job creation & polling                                             */
  /* ------------------------------------------------------------------ */
  function collectOverrides() {
    const overrides = {};
    const agg = parseInt($("aggSlider").value, 10);
    if (agg !== 0) overrides.aggression = agg;
    return overrides;
  }

  function collectPostprocess() {
    const extra = ($("dnSlider").value / 100) * 0.9;
    const pp = {};
    if (extra > 0) pp.denoise = +extra.toFixed(2);
    const dr = $("drSlider").value / 100;
    if (dr > 0) pp.dereverb = +dr.toFixed(2);
    const rb = $("rbSlider").value / 100;
    if (rb > 0) pp.reduce_bleed = +rb.toFixed(2);
    return pp;
  }

  async function startJob(usePreview) {
    if (!state.upload) { toast("请先选择音频文件", true); return; }
    const previewVal = usePreview === false ? "" : $("previewSelect").value;

    const ensemble = Array.from($("ensembleModels").selectedOptions)
      .map((o) => o.value.split("::"))
      .filter((pair) => pair.length === 2);

    const payload = {
      input_path: state.upload.path,
      stems: state.stems,
      engine: state.engine,
      model: state.model || null,
      preset: state.preset,
      overrides: collectOverrides(),
      postprocess: collectPostprocess(),
      ensemble_models: ensemble.length >= 1 ? ensemble : null,
      ensemble_algorithm: $("ensembleAlgo").value,
      output_format: $("formatSelect").value,
      preview_seconds: previewVal ? Number(previewVal) : null,
    };

    try {
      $("startBtn").disabled = true;
      const res = await api("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.jobId = res.job_id;
      showProgress({ status: "queued", progress: 0, stage: "排队中" });
      pollJob();
    } catch (err) {
      toast(err.message, true);
      $("startBtn").disabled = false;
    }
  }

  function pollJob() {
    clearInterval(state.pollTimer);
    const tick = async () => {
      if (!state.jobId) return;
      try {
        const data = await api(`/api/jobs/${state.jobId}`);
        const job = data.job;
        state.job = job;
        updateProgress(job);
        if (job.status === "done") {
          clearInterval(state.pollTimer);
          $("startBtn").disabled = false;
          showResults(job);
          loadHistory();
        } else if (job.status === "failed" || job.status === "cancelled") {
          clearInterval(state.pollTimer);
          $("startBtn").disabled = false;
          toast(job.status === "cancelled" ? "任务已取消" : "分离失败: " + (job.error || "未知错误"), true);
          loadHistory();
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        toast("查询任务失败: " + err.message, true);
        $("startBtn").disabled = false;
      }
    };
    tick();
    state.pollTimer = setInterval(tick, 420);
  }

  function showProgress(job) {
    $("progressCard").classList.remove("hidden");
    updateProgress(job);
  }

  function updateProgress(job) {
    $("progressCard").classList.remove("hidden");
    const pct = Math.round((job.progress || 0) * 100);
    $("progressPct").textContent = pct + "%";
    $("progressRing").style.setProperty("--p", pct);
    $("progressStage").textContent = job.stage || STATUS_TEXT[job.status] || "";
    const eng = job.engine || (job.params && job.params.engine) || "";
    const model = job.model || (job.params && job.params.model) || "";
    $("progressModel").textContent = [eng, model].filter(Boolean).join(" · ");
    if (job.created) {
      const elapsed = Math.max(0, Date.now() / 1000 - job.created);
      $("progressTime").textContent = `已用时 ${fmtTime(elapsed)}` + (job.duration ? ` · 音频 ${fmtTime(job.duration)}` : "");
    }
    const result = job.result || {};
    if (result.log && result.log.length) {
      $("progressLog").textContent = result.log.join("\n");
    }
  }

  /* ------------------------------------------------------------------ */
  /* results + audio mixer                                              */
  /* ------------------------------------------------------------------ */
  function showResults(job) {
    const result = job.result || {};
    const stems = result.stems || {};
    const peaks = result.peaks || {};
    const names = Object.keys(stems);
    if (!names.length) { toast("未生成任何音轨", true); return; }

    $("resultsCard").classList.remove("hidden");
    state.duration = result.duration || 0;
    $("durTime").textContent = fmtTime(state.duration);
    $("resultMeta").textContent = `${job.engine || ""} · ${(job.model || "").split("/").pop()}` +
      (result.elapsed ? ` · 耗时 ${result.elapsed.toFixed(1)}s` : "");

    const fallback = (result.meta || {}).fallback;
    if (fallback) {
      $("resultMeta").textContent += " · ⚠ 已回退内置引擎";
      toast(`未能使用 ${fallback.from || "AI 引擎"}，已用内置引擎完成。原因：${fallback.reason || "未知"}`, true);
    }

    destroyAudio();
    const container = $("stems");
    container.innerHTML = "";

    const all = names.slice();
    if (peaks.mix) all.push("mix");

    all.forEach((name) => {
      const el = buildStemRow(name, job, result);
      container.appendChild(el);
    });

    // reconstruction badge
    const badge = $("reconBadge");
    if (stems.vocals && stems.instrumental) {
      badge.textContent = "✓ 人声 + 伴奏 = 原曲（可完美重建）";
    } else {
      badge.textContent = "";
    }

    ensureAudio(job, all);
    $("playBtn").disabled = false;
    state.currentTime = 0;
    applyMixer();
    drawAll();
    requestAnimationFrame(loopDraw);
  }

  function buildStemRow(name, job, result) {
    const row = document.createElement("div");
    row.className = "stem";

    const head = document.createElement("div");
    head.className = "stem-head";
    const label = STEM_LABELS[name] || name;
    head.innerHTML = `<div class="stem-name">${label}<span class="flag">${name}</span></div>`;
    row.appendChild(head);

    const wave = document.createElement("div");
    wave.className = "stem-wave";
    const canvas = document.createElement("canvas");
    wave.appendChild(canvas);
    row.appendChild(wave);

    const controls = document.createElement("div");
    controls.className = "stem-controls";

    const mute = document.createElement("button");
    mute.className = "mini-btn mute";
    mute.textContent = "静音";
    mute.onclick = () => {
      const p = state.audio.players[name];
      p.mute = !p.mute;
      mute.classList.toggle("on", p.mute);
      applyMixer();
    };

    const solo = document.createElement("button");
    solo.className = "mini-btn solo";
    solo.textContent = "独奏";
    solo.onclick = () => {
      state._solo = state._solo === name ? null : name;
      document.querySelectorAll(".stem-controls .solo").forEach((b) => b.classList.remove("on"));
      if (state._solo) solo.classList.add("on");
      applyMixer();
    };

    const vol = document.createElement("input");
    vol.type = "range";
    vol.min = "0"; vol.max = "150"; vol.value = "100";
    vol.oninput = () => {
      const p = state.audio.players[name];
      p.gainValue = Number(vol.value) / 100;
      applyMixer();
    };

    const dl = document.createElement("a");
    dl.className = "dl-link";
    dl.textContent = "下载";
    dl.href = `/api/jobs/${job.id}/audio/${name}?download=1`;

    controls.append(mute, solo, vol, dl);
    row.appendChild(controls);

    const peakArr = (result.peaks && result.peaks[name]) || [];
    drawWaveBase(canvas, peakArr, STEM_COLORS[name] || ["#7c5cff", "#22d3ee"]);
    wave.addEventListener("click", (e) => {
      const rect = wave.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      seek(frac * state.duration);
    });
    row._canvas = canvas;
    row._peaks = peakArr;
    return row;
  }

  function drawWaveBase(canvas, peaks, colors) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 54;
    canvas.width = Math.max(1, Math.floor(w * dpr));
    canvas.height = Math.max(1, Math.floor(h * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // cache the static bar art on an offscreen canvas
    const off = document.createElement("canvas");
    off.width = canvas.width; off.height = canvas.height;
    const octx = off.getContext("2d");
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const grad = octx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, colors[0]);
    grad.addColorStop(1, colors[1]);
    octx.fillStyle = grad;
    const n = peaks.length || 1;
    const barW = Math.max(1, (w / n) * 0.72);
    for (let i = 0; i < n; i++) {
      const x = (i / n) * w;
      const amp = Math.max(0.02, peaks[i] || 0);
      const bh = amp * (h - 6);
      octx.globalAlpha = 0.9;
      octx.fillRect(x, (h - bh) / 2, barW, bh);
    }
    canvas._off = off;
    canvas._ctx = ctx;
    canvas._w = w; canvas._h = h;
  }

  function drawPlayhead(canvas) {
    const ctx = canvas._ctx, w = canvas._w, h = canvas._h;
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (canvas._off) ctx.drawImage(canvas._off, 0, 0, w, h);
    const frac = state.duration ? state.currentTime / state.duration : 0;
    const x = frac * w;
    // dim the played part
    ctx.fillStyle = "rgba(5,8,16,.45)";
    ctx.fillRect(0, 0, x, h);
    ctx.fillStyle = "rgba(255,255,255,.92)";
    ctx.fillRect(x - 0.75, 0, 1.5, h);
  }

  function drawAll() {
    document.querySelectorAll(".stem").forEach((row) => {
      if (row._canvas) drawPlayhead(row._canvas);
    });
  }

  function loopDraw() {
    if (state.playing) {
      const p = state.audio && state.audio.players[state.order?.[0]];
      const t = p && p.el ? p.el.currentTime : state.currentTime;
      state.currentTime = t;
      $("curTime").textContent = fmtTime(t);
      drawAll();
      if (state.loop && state.duration && t >= state.duration - 0.05) seek(0);
    }
    state.raf = requestAnimationFrame(loopDraw);
  }

  function ensureAudio(job, names) {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const master = ctx.createGain();
    master.gain.value = 0.9;
    master.connect(ctx.destination);
    const players = {};
    const order = [];
    names.forEach((name) => {
      const el = new Audio(`/api/jobs/${job.id}/audio/${name}`);
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      let node = null;
      try {
        node = ctx.createMediaElementSource(el);
      } catch (e) { /* ignore */ }
      const gain = ctx.createGain();
      gain.gain.value = 1;
      if (node) node.connect(gain);
      gain.connect(master);
      players[name] = { el, gain, node, mute: false, gainValue: 1, isMix: name === "mix" };
      order.push(name);
    });
    state.audio = { ctx, master, players };
    state.order = order;
    state._solo = null;
  }

  function destroyAudio() {
    if (!state.audio) return;
    Object.values(state.audio.players).forEach((p) => {
      try { p.el.pause(); p.el.src = ""; } catch (_) {}
    });
    try { state.audio.ctx.close(); } catch (_) {}
    state.audio = null;
    state.playing = false;
    $("playBtn").textContent = "▶";
  }

  function applyMixer() {
    if (!state.audio) return;
    const masterVol = Number($("masterVol").value) / 100;
    state.audio.master.gain.value = masterVol;
    const solo = state._solo;
    Object.entries(state.audio.players).forEach(([name, p]) => {
      let active;
      if (state.ab === "mix") {
        active = p.isMix;
      } else {
        active = !p.isMix;
      }
      if (solo && state.ab === "stems") active = active && name === solo;
      const target = active && !p.mute ? p.gainValue : 0;
      p.gain.gain.setTargetAtTime(target, state.audio.ctx.currentTime, 0.01);
    });
  }

  function play() {
    if (!state.audio) return;
    if (state.audio.ctx.state === "suspended") state.audio.ctx.resume();
    const t = state.currentTime;
    Object.values(state.audio.players).forEach((p) => {
      try { p.el.currentTime = t; } catch (_) {}
      const res = p.el.play();
      if (res && res.catch) res.catch(() => {});
    });
    state.playing = true;
    $("playBtn").textContent = "❚❚";
  }

  function pause() {
    if (!state.audio) return;
    Object.values(state.audio.players).forEach((p) => { try { p.el.pause(); } catch (_) {} });
    state.playing = false;
    $("playBtn").textContent = "▶";
  }

  function seek(t) {
    state.currentTime = Math.max(0, Math.min(state.duration, t));
    if (state.audio) {
      Object.values(state.audio.players).forEach((p) => { try { p.el.currentTime = state.currentTime; } catch (_) {} });
    }
    $("curTime").textContent = fmtTime(state.currentTime);
    drawAll();
  }

  /* ------------------------------------------------------------------ */
  /* history                                                            */
  /* ------------------------------------------------------------------ */
  async function loadHistory() {
    try {
      const data = await api("/api/jobs?limit=25");
      const box = $("history");
      box.innerHTML = "";
      if (!data.jobs.length) {
        box.innerHTML = '<div class="muted small">暂无任务</div>';
        return;
      }
      data.jobs.forEach((job) => {
        const item = document.createElement("div");
        item.className = "hist-item";
        const name = document.createElement("div");
        name.className = "hist-name";
        name.textContent = job.input_name || job.id;
        const st = document.createElement("span");
        st.className = "hist-status st-" + job.status;
        st.textContent = STATUS_TEXT[job.status] || job.status;
        const del = document.createElement("span");
        del.className = "hist-del";
        del.textContent = "✕";
        del.title = "删除任务";
        del.onclick = async (e) => {
          e.stopPropagation();
          try {
            await api(`/api/jobs/${job.id}`, { method: "DELETE" });
            loadHistory();
          } catch (err) { toast(err.message, true); }
        };
        item.append(name, st, del);
        item.onclick = () => openHistoryJob(job);
        box.appendChild(item);
      });
    } catch (_) { /* ignore */ }
  }

  async function openHistoryJob(job) {
    if (job.status === "done" && job.result && job.result.stems) {
      state.jobId = job.id;
      state.job = job;
      state.upload = { path: job.input_path, name: job.input_name, info: {} };
      $("fileInfo").classList.remove("hidden");
      $("dropzone").classList.add("hidden");
      $("fiName").textContent = job.input_name || job.id;
      $("fiMeta").textContent = `历史任务 · ${(job.engine || "")} ${(job.model || "").split("/").pop()}`;
      $("startBtn").disabled = false;
      showResults(job);
    } else if (job.status === "running" || job.status === "queued") {
      state.jobId = job.id;
      showProgress(job);
      pollJob();
    } else {
      toast(`该任务状态: ${STATUS_TEXT[job.status] || job.status}` + (job.error ? ` · ${job.error}` : ""), true);
    }
  }

  /* ------------------------------------------------------------------ */
  /* wiring                                                             */
  /* ------------------------------------------------------------------ */
  function wire() {
    setupUpload();
    $("startBtn").addEventListener("click", () => startJob());
    $("cancelBtn").addEventListener("click", async () => {
      if (!state.jobId) return;
      try { await api(`/api/jobs/${state.jobId}/cancel`, { method: "POST" }); } catch (_) {}
    });
    $("refreshHistory").addEventListener("click", loadHistory);
    $("playBtn").addEventListener("click", () => (state.playing ? pause() : play()));
    $("masterVol").addEventListener("input", applyMixer);
    $("loopBtn").addEventListener("click", () => {
      state.loop = !state.loop;
      $("loopBtn").classList.toggle("on", state.loop);
      toast(state.loop ? "循环播放已开启" : "循环播放已关闭");
    });
    $("downloadAllBtn").addEventListener("click", () => {
      if (!state.job || !state.job.result) return;
      Object.keys(state.job.result.stems || {}).forEach((name, i) => {
        setTimeout(() => {
          const a = document.createElement("a");
          a.href = `/api/jobs/${state.job.id}/audio/${name}?download=1`;
          a.download = "";
          document.body.appendChild(a);
          a.click();
          a.remove();
        }, i * 350);
      });
    });
    [
      ["aggSlider", "aggVal"], ["dnSlider", "dnVal"], ["drSlider", "drVal"], ["rbSlider", "rbVal"],
    ].forEach(([slider, out]) => {
      const s = $(slider);
      s.addEventListener("input", () => { $(out).textContent = s.value; });
    });
    window.addEventListener("resize", () => {
      if (!state.job || !state.job.result) return;
      const peaks = state.job.result.peaks || {};
      document.querySelectorAll(".stem").forEach((row) => {
        const name = row.querySelector(".flag").textContent;
        if (row._canvas && peaks[name]) drawWaveBase(row._canvas, peaks[name], STEM_COLORS[name] || ["#7c5cff", "#22d3ee"]);
      });
      drawAll();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    wire();
    boot();
  });
})();
