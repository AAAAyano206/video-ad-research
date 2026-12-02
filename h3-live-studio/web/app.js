(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [
    ...root.querySelectorAll(selector),
  ];
  const STORAGE_KEY = "h3-live-studio:last-job";
  const TERMINAL = new Set(["succeeded", "failed", "interrupted"]);
  const STAGE_NAMES = {
    queued: "等待调度",
    starting: "启动 ModelArts",
    modelarts: "H3 生成",
    generating: "H3 生成",
    shot_ready: "镜头已回传",
    download: "镜头回传",
    downloading: "镜头回传",
    hypit: "Hypit 组片",
    render: "Hypit 组片",
    rendering: "Hypit 组片",
    verified: "成片已核验",
    complete: "已完成",
    failed: "执行失败",
    interrupted: "已中断",
  };
  const state = {
    config: null,
    job: null,
    timer: null,
    clock: null,
    view: "compare",
    muted: true,
    healthy: false,
    submitting: false,
    pendingRequest: null,
  };
  const el = {
    form: $("#job-form"),
    shots: $("#shot-options"),
    strength: $("#strength"),
    strengthOutput: $("#strength-output"),
    strengthMin: $("#strength-min"),
    strengthMax: $("#strength-max"),
    submit: $("#submit-job"),
    note: $("#form-note"),
    modelHealth: $("#modelarts-status"),
    hypitHealth: $("#hypit-status"),
    healthRefresh: $("#refresh-health"),
    baseline: $("#baseline-video"),
    baselineEmpty: $("#baseline-empty"),
    result: $("#result-video"),
    resultEmpty: $("#result-empty"),
    resultLabel: $("#result-label"),
    resultState: $("#result-state"),
    grid: $("#media-grid"),
    play: $("#play-button"),
    seek: $("#seek"),
    elapsed: $("#elapsed"),
    duration: $("#duration"),
    mute: $("#mute-button"),
    download: $("#download-result"),
    receipt: $("#download-receipt"),
    body: $("#job-body"),
    empty: $("#empty-job"),
    overview: $("#job-overview"),
    status: $("#job-status"),
    jobId: $("#job-id"),
    message: $("#job-message"),
    modelJobId: $("#model-job-id"),
    stage: $("#job-stage"),
    started: $("#job-started"),
    elapsedJob: $("#job-elapsed"),
    clock: $("#job-clock"),
    refresh: $("#refresh-job"),
    events: $("#event-list"),
    error: $("#error-panel"),
    errorDetail: $("#error-detail"),
    toast: $("#toast"),
  };

  function toast(message) {
    el.toast.textContent = message;
    el.toast.classList.add("show");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => el.toast.classList.remove("show"), 2200);
  }
  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
    const contentType = response.headers.get("content-type") || "";
    const body = contentType.includes("json")
      ? await response.json()
      : { detail: await response.text() };
    if (!response.ok)
      throw new Error(
        body.detail || body.error || `请求失败 ${response.status}`,
      );
    return body;
  }
  function setConnection(node, service) {
    node.classList.toggle("ok", !!service?.ok);
    node.classList.toggle("bad", service?.ok === false);
    $("span", node).textContent =
      `${node === el.modelHealth ? "ModelArts" : "Hypit"} ${service?.ok ? "已连接" : service?.ok === false ? "不可用" : "检查中"}`;
    node.title = service?.detail || "";
  }
  function updateSubmit() {
    el.submit.disabled =
      !state.healthy ||
      state.submitting ||
      Boolean(state.job && !TERMINAL.has(state.job.status));
  }
  async function loadHealth() {
    setConnection(el.modelHealth, null);
    setConnection(el.hypitHealth, null);
    try {
      const health = await api("/api/health");
      setConnection(el.modelHealth, health.modelarts);
      setConnection(el.hypitHealth, health.hypit);
      state.healthy = !!health.modelarts?.ok && !!health.hypit?.ok;
      updateSubmit();
      return state.healthy;
    } catch (error) {
      setConnection(el.modelHealth, { ok: false, detail: error.message });
      setConnection(el.hypitHealth, { ok: false, detail: error.message });
      state.healthy = false;
      updateSubmit();
      return false;
    }
  }
  function renderConfig(config) {
    state.config = config;
    el.shots.innerHTML = (config.shots || [])
      .map(
        (shot, index) =>
          `<div class="shot-option"><input type="radio" name="scene" id="shot-${escapeHtml(shot.id)}" value="${escapeHtml(shot.id)}" ${index === 0 ? "checked" : ""}><label for="shot-${escapeHtml(shot.id)}"><span>${escapeHtml(shot.label)}</span><small>${shot.id === "closing" ? "替换广告末镜" : "替换广告开场"}</small></label></div>`,
      )
      .join("");
    const strengths = (config.strengths || [])
      .map(Number)
      .filter(Number.isFinite);
    const min = Number.isFinite(Number(config.min_strength))
      ? Number(config.min_strength)
      : strengths.length
        ? Math.min(...strengths)
        : 0;
    const max = Number.isFinite(Number(config.max_strength))
      ? Number(config.max_strength)
      : strengths.length
        ? Math.max(...strengths)
        : 4.5;
    el.strength.min = String(min);
    el.strength.max = String(max);
    el.strength.step =
      strengths.length > 1
        ? String(
            Math.min(
              ...strengths
                .slice(1)
                .map((v, i) => Math.abs(v - strengths[i]))
                .filter(Boolean),
            ),
          )
        : "0.25";
    el.strength.value = String(config.default_strength);
    el.strength.disabled = false;
    el.strengthOutput.value = Number(config.default_strength).toFixed(2);
    el.strengthMin.textContent = String(min);
    el.strengthMax.textContent = String(max);
    if (config.baseline_url)
      setVideo(el.baseline, config.baseline_url, el.baselineEmpty);
    syncSelectedOptions();
  }
  async function loadConfig() {
    try {
      const config = await api("/api/config");
      renderConfig(config);
      const healthy = await loadHealth();
      updateSubmit();
      el.note.textContent = healthy
        ? "提交将启动一次 H3 推理。刷新或重新打开页面可继续查看。"
        : "生成链路未完全就绪，请查看顶部连接状态。";
    } catch (error) {
      el.shots.innerHTML = '<p class="form-note">读取配置失败</p>';
      el.note.textContent = error.message;
      toast(error.message);
    }
  }
  function escapeHtml(value) {
    return String(value ?? "").replace(
      /[&<>'"]/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          "'": "&#39;",
          '"': "&quot;",
        })[c],
    );
  }
  function requestId() {
    return crypto.randomUUID();
  }
  function selectedOptions() {
    return {
      scene: $("input[name=scene]:checked", el.form)?.value,
      strength: Number(el.strength.value),
      request_id: requestId(),
    };
  }
  function syncSelectedOptions() {
    const options = state.job?.options;
    if (!options || !state.config) return;
    const shot = $(
      `input[name=scene][value="${CSS.escape(options.scene || "")}"]`,
      el.form,
    );
    if (shot) shot.checked = true;
    if (Number.isFinite(Number(options.strength))) {
      el.strength.value = String(options.strength);
      el.strengthOutput.value = Number(options.strength).toFixed(2);
    }
  }
  function resetResultForNewJob() {
    el.result.pause();
    el.result.removeAttribute("src");
    el.result.load();
    el.result.classList.remove("ready");
    delete el.result.dataset.url;
    delete el.result.dataset.fullUrl;
    delete el.result.dataset.shotUrl;
    el.resultEmpty.hidden = false;
    el.resultLabel.textContent = "生成成片";
    el.resultState.textContent = "本次任务运行中";
    const shotButton = $("[data-view=shot]");
    shotButton.disabled = true;
    if (state.view !== "compare") setView("compare");
    [el.download, el.receipt].forEach((link) => {
      link.removeAttribute("href");
      link.classList.add("disabled");
      link.setAttribute("aria-disabled", "true");
    });
    updateTransport();
  }
  async function submitJob(event) {
    event.preventDefault();
    if (el.submit.disabled) return;
    const options = state.pendingRequest || selectedOptions();
    if (!options.scene || !Number.isFinite(options.strength)) {
      toast("请先完成生成设置");
      return;
    }
    state.submitting = true;
    state.pendingRequest = options;
    sessionStorage.setItem("h3-live-studio:pending", JSON.stringify(options));
    if (!state.job || TERMINAL.has(state.job.status)) resetResultForNewJob();
    el.submit.disabled = true;
    el.submit.querySelector("span").textContent = "正在提交真实任务";
    try {
      const data = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify(options),
      });
      if (!data.job?.id) throw new Error("服务器没有返回任务 ID");
      state.pendingRequest = null;
      sessionStorage.removeItem("h3-live-studio:pending");
      const url = new URL(location.href);
      url.searchParams.set("job", data.job.id);
      history.replaceState(null, "", url);
      localStorage.setItem(STORAGE_KEY, data.job.id);
      acceptJob(data.job);
      startPolling();
      toast("真实任务已提交");
    } catch (error) {
      toast(error.message);
      el.note.textContent = `提交结果未确认。再次点击会沿用请求 ${options.request_id}，不会另建任务。`;
    } finally {
      el.submit.querySelector("span").textContent = "实时生成并替换";
      state.submitting = false;
      updateSubmit();
    }
  }
  function acceptJob(job) {
    state.job = job;
    syncSelectedOptions();
    el.empty.hidden = true;
    el.overview.hidden = false;
    el.events.hidden = false;
    el.refresh.disabled = false;
    el.body.classList.remove("idle");
    el.jobId.textContent = job.id || "—";
    el.message.textContent = job.message || "等待服务器更新";
    el.stage.textContent = STAGE_NAMES[job.stage] || job.stage || "—";
    el.started.textContent = formatDate(job.started_at || job.created_at);
    el.status.className = `status-badge ${job.status || "queued"}`;
    $("span", el.status).textContent = statusName(job.status);
    const modelId = findEventValue(job.events, ["prompt_id"]) || job.prompt_id;
    el.modelJobId.textContent = modelId || "等待返回";
    renderEvents(job.events || []);
    renderMedia(job);
    renderError(job);
    updateClock();
    updateSubmit();
    if (TERMINAL.has(job.status)) stopPolling();
  }
  function findEventValue(events, keys) {
    for (const event of [...(events || [])].reverse())
      for (const key of keys) if (event[key]) return event[key];
    return null;
  }
  function statusName(status) {
    return (
      {
        queued: "排队中",
        running: "运行中",
        succeeded: "已完成",
        failed: "失败",
        interrupted: "已中断",
      }[status] ||
      status ||
      "未知"
    );
  }
  function renderEvents(events) {
    el.events.innerHTML = events
      .map(
        (event) =>
          `<li><time>${formatTime(event.at)}</time><b>${escapeHtml(STAGE_NAMES[event.stage] || event.stage || "执行")}</b><p>${escapeHtml(event.message || "")}${event.job_id || event.task_id ? `<small>任务 ${escapeHtml(event.job_id || event.task_id)}</small>` : ""}</p></li>`,
      )
      .join("");
  }
  function renderMedia(job) {
    const media = job.media || {};
    if (media.shot_url) {
      const firstShot = !el.result.dataset.shotUrl;
      el.result.dataset.shotUrl = media.shot_url;
      $("[data-view=shot]").disabled = false;
      if (firstShot && !media.video_url) setView("shot");
    }
    if (media.receipt_url) {
      el.receipt.href = media.receipt_url;
      el.receipt.classList.remove("disabled");
      el.receipt.setAttribute("aria-disabled", "false");
    }
    if (job.status === "succeeded" && media.video_url) {
      const focus = job.options?.scene === "opening" ? 3 : 15;
      el.result.dataset.fullUrl = media.video_url;
      el.result.dataset.pendingFocus = String(focus);
      if (state.view !== "compare") setView("compare");
      else setVideo(el.result, media.video_url, el.resultEmpty, focus);
      el.resultLabel.textContent = "本次生成成片";
      el.resultState.textContent = "真实任务输出";
      el.download.href = media.video_url;
      el.download.classList.remove("disabled");
      el.download.setAttribute("aria-disabled", "false");
    }
    if (job.status === "succeeded" && !media.video_url) {
      el.resultState.textContent = "等待媒体地址";
    }
  }
  function renderError(job) {
    const failed = job.status === "failed" || job.status === "interrupted";
    el.error.hidden = !failed;
    if (failed)
      el.errorDetail.textContent =
        job.error || job.detail || job.message || "服务器未提供失败详情";
  }
  function setVideo(video, url, empty, focusTime = null) {
    if (video.dataset.url === url) {
      const focus = Number.isFinite(focusTime)
        ? focusTime
        : Number(video.dataset.pendingFocus);
      delete video.dataset.pendingFocus;
      if (Number.isFinite(focus) && video.classList.contains("ready")) {
        video.pause();
        video.currentTime = Math.min(focus, Math.max(0, video.duration - 0.05));
        if (
          video === el.result &&
          state.view === "compare" &&
          el.baseline.classList.contains("ready")
        ) {
          el.baseline.pause();
          el.baseline.currentTime = video.currentTime;
        }
        updateTransport(video.currentTime);
      }
      return;
    }
    video.dataset.url = url;
    video.src = url;
    video.load();
    video.classList.remove("ready");
    empty.hidden = false;
    video.addEventListener(
      "loadedmetadata",
      () => {
        video.classList.add("ready");
        empty.hidden = true;
        const focus = Number.isFinite(focusTime)
          ? focusTime
          : Number(video.dataset.pendingFocus);
        delete video.dataset.pendingFocus;
        if (Number.isFinite(focus)) {
          video.currentTime = Math.min(
            focus,
            Math.max(0, video.duration - 0.05),
          );
          if (
            video === el.result &&
            state.view === "compare" &&
            el.baseline.classList.contains("ready")
          )
            el.baseline.currentTime = video.currentTime;
        }
        updateTransport(Number.isFinite(focus) ? video.currentTime : null);
      },
      { once: true },
    );
    video.addEventListener(
      "error",
      () => {
        empty.hidden = false;
        toast("视频加载失败，请刷新任务");
      },
      { once: true },
    );
  }
  function clearResultVideo() {
    el.result.pause();
    el.result.removeAttribute("src");
    el.result.load();
    el.result.classList.remove("ready");
    delete el.result.dataset.url;
    el.resultEmpty.hidden = false;
  }
  function applyAudioState() {
    activeVideos().forEach((video, index) => {
      video.muted = state.muted || index > 0;
    });
  }
  async function refreshJob() {
    if (!state.job?.id) return;
    try {
      const id = state.job.id;
      const data = await api(`/api/jobs/${encodeURIComponent(id)}`);
      if (state.job?.id === id) acceptJob(data.job || data);
    } catch (error) {
      toast(`读取任务失败：${error.message}`);
    }
  }
  function startPolling() {
    stopPolling();
    if (!state.job || TERMINAL.has(state.job.status)) return;
    state.timer = setInterval(refreshJob, 1500);
    refreshJob();
  }
  function stopPolling() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
  }
  async function restoreJob() {
    const pending = sessionStorage.getItem("h3-live-studio:pending");
    if (pending) {
      try {
        state.pendingRequest = JSON.parse(pending);
      } catch {
        sessionStorage.removeItem("h3-live-studio:pending");
      }
    }
    let id =
      state.pendingRequest?.request_id ||
      new URLSearchParams(location.search).get("job") ||
      localStorage.getItem(STORAGE_KEY);
    try {
      if (!id) {
        const data = await api("/api/jobs");
        const jobs = (data.jobs || []).filter((job) => job.options?.mode !== "prompt50");
        const candidate =
          jobs.find((job) => !TERMINAL.has(job.status)) || jobs[0];
        id = candidate?.id;
      }
      if (!id) return;
      const data = await api(`/api/jobs/${encodeURIComponent(id)}`);
      acceptJob(data.job || data);
      if (state.pendingRequest?.request_id === state.job.id) {
        state.pendingRequest = null;
        sessionStorage.removeItem("h3-live-studio:pending");
        const url = new URL(location.href);
        url.searchParams.set("job", state.job.id);
        history.replaceState(null, "", url);
      }
      localStorage.setItem(STORAGE_KEY, state.job.id);
      if (!TERMINAL.has(state.job.status)) startPolling();
    } catch (error) {
      if (localStorage.getItem(STORAGE_KEY) === id)
        localStorage.removeItem(STORAGE_KEY);
    }
  }
  function updateClock() {
    if (!state.job) {
      el.clock.textContent = "尚未提交";
      return;
    }
    const start = new Date(
      state.job.started_at || state.job.created_at,
    ).getTime();
    const end = state.job.finished_at
      ? new Date(state.job.finished_at).getTime()
      : Date.now();
    const seconds = Math.max(0, Math.floor((end - start) / 1000));
    const value = formatDuration(seconds);
    el.clock.textContent = TERMINAL.has(state.job.status)
      ? `完成用时 ${value}`
      : `已运行 ${value}`;
    el.elapsedJob.textContent = value;
  }
  function formatDuration(seconds) {
    const m = Math.floor(seconds / 60),
      s = seconds % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  function formatDate(value) {
    if (!value) return "—";
    const d = new Date(value);
    return Number.isNaN(d.getTime())
      ? String(value)
      : new Intl.DateTimeFormat("zh-CN", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }).format(d);
  }
  function formatTime(value) {
    if (!value) return "—";
    const d = new Date(value);
    return Number.isNaN(d.getTime())
      ? String(value)
      : new Intl.DateTimeFormat("zh-CN", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }).format(d);
  }
  function formatMediaTime(seconds) {
    const safe = Math.max(0, seconds || 0),
      m = Math.floor(safe / 60),
      s = safe - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
  }
  function activeVideos() {
    if (state.view === "shot")
      return el.result.dataset.shotUrl ? [el.result] : [];
    return [el.baseline, el.result].filter((v) =>
      v.classList.contains("ready"),
    );
  }
  function updateTransport(focusTime = null) {
    const videos = activeVideos();
    const master = videos[0];
    const duration = Math.min(
      ...videos.map((v) => v.duration).filter(Number.isFinite),
    );
    el.play.disabled = !videos.length;
    el.seek.disabled = !videos.length;
    el.mute.disabled = !videos.length;
    if (master && Number.isFinite(duration)) {
      el.seek.max = String(duration);
      el.duration.textContent = formatMediaTime(duration);
      const time = Number.isFinite(focusTime) ? focusTime : master.currentTime;
      el.seek.value = String(time);
      el.elapsed.textContent = formatMediaTime(time);
    }
  }
  async function togglePlay() {
    const videos = activeVideos();
    if (!videos.length) return;
    const playing = !videos[0].paused;
    if (playing) {
      videos.forEach((v) => v.pause());
      el.play.classList.remove("playing");
      return;
    }
    const time = Number(el.seek.value);
    videos.forEach((v) => (v.currentTime = time));
    applyAudioState();
    const results = await Promise.allSettled(videos.map((v) => v.play()));
    if (results.some((v) => v.status === "rejected")) {
      toast("浏览器未能开始播放，请再试一次");
      return;
    }
    el.play.classList.add("playing");
    requestAnimationFrame(syncPlayback);
  }
  function syncPlayback() {
    const videos = activeVideos(),
      master = videos[0];
    if (!master || master.paused) {
      el.play.classList.remove("playing");
      return;
    }
    const time = master.currentTime;
    videos.slice(1).forEach((v) => {
      if (Math.abs(v.currentTime - time) > 0.08) v.currentTime = time;
    });
    el.seek.value = String(time);
    el.elapsed.textContent = formatMediaTime(time);
    requestAnimationFrame(syncPlayback);
  }
  function seekVideos(time) {
    activeVideos().forEach((v) => (v.currentTime = time));
    el.elapsed.textContent = formatMediaTime(time);
  }
  function setView(view) {
    if (view === "shot" && !el.result.dataset.shotUrl) return;
    activeVideos().forEach((video) => video.pause());
    state.view = view;
    el.play.classList.remove("playing");
    $$("[data-view]").forEach((button) =>
      button.classList.toggle("active", button.dataset.view === view),
    );
    el.grid.classList.toggle("shot-view", view === "shot");
    if (view === "shot") {
      setVideo(el.result, el.result.dataset.shotUrl, el.resultEmpty);
      el.resultLabel.textContent = "本次生成镜头";
      el.resultState.textContent = "H3 真实回传";
    } else if (el.result.dataset.fullUrl) {
      setVideo(el.result, el.result.dataset.fullUrl, el.resultEmpty);
      el.resultLabel.textContent = "本次生成成片";
      el.resultState.textContent = "真实任务输出";
    } else {
      clearResultVideo();
      el.resultLabel.textContent = "生成成片";
      el.resultState.textContent =
        state.job && !TERMINAL.has(state.job.status)
          ? "Hypit 组片中"
          : "等待生成";
    }
    applyAudioState();
    updateTransport();
  }

  el.strength.addEventListener(
    "input",
    () => (el.strengthOutput.value = Number(el.strength.value).toFixed(2)),
  );
  el.form.addEventListener("submit", submitJob);
  el.healthRefresh.addEventListener("click", async () => {
    const healthy = await loadHealth();
    updateSubmit();
    toast(healthy ? "生成链路连接正常" : "生成链路未完全就绪");
  });
  el.refresh.addEventListener("click", refreshJob);
  el.play.addEventListener("click", togglePlay);
  el.seek.addEventListener("input", () => seekVideos(Number(el.seek.value)));
  el.mute.addEventListener("click", () => {
    state.muted = !state.muted;
    applyAudioState();
    toast(state.muted ? "声音已关闭" : "已播放一条音轨");
  });
  $$("[data-view]").forEach((button) =>
    button.addEventListener("click", () => setView(button.dataset.view)),
  );
  [el.baseline, el.result].forEach((video) =>
    video.addEventListener("pause", () => {
      if (activeVideos().every((v) => v.paused))
        el.play.classList.remove("playing");
    }),
  );
  state.clock = setInterval(updateClock, 1000);
  Promise.all([loadConfig(), restoreJob()]);
})();
