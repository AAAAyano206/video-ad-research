(() => {
  "use strict";

  const FPS = 24;
  const MODES = {
    matrix: { frames: 432, previewFrame: 48, label: "四版组合" },
    dissolve: { frames: 408, previewFrame: 360, label: "叠化边界" },
    body: { frames: 144, previewFrame: 72, label: "车型变化" },
  };
  const DRIFT_TOLERANCE_SECONDS = 0.065;

  const controls = {
    play: document.querySelector("#play"),
    sound: document.querySelector("#sound"),
    back: document.querySelector("#back"),
    next: document.querySelector("#next"),
    seek: document.querySelector("#seek"),
    frame: document.querySelector("#frame-readout"),
    elapsed: document.querySelector("#elapsed"),
    total: document.querySelector("#total"),
    shot: document.querySelector("#shot-label"),
    status: document.querySelector("#status"),
    timeline: document.querySelector("#timeline"),
  };

  let mode = "matrix";
  let frame = 0;
  let playing = false;
  let soundEnabled = false;
  let animationFrame = 0;
  let fallbackFilm = null;
  let playGeneration = 0;
  let starting = false;

  function modeSpec(selectedMode = mode) {
    const fallback = MODES[selectedMode];
    const panel = document.querySelector(`[data-panel="${selectedMode}"]`);
    const frames = Number.parseInt(panel?.dataset.frames, 10);
    const previewFrame = Number.parseInt(panel?.dataset.initialFrame, 10);
    return {
      ...fallback,
      frames: Number.isFinite(frames) ? frames : fallback.frames,
      previewFrame: Number.isFinite(previewFrame) ? previewFrame : fallback.previewFrame,
    };
  }

  function activePanel() {
    return document.querySelector(`[data-panel="${mode}"]`);
  }

  function activeVideos() {
    return [...(activePanel()?.querySelectorAll("video[data-video]") ?? [])];
  }

  function masterVideo() {
    const videos = activeVideos();
    return videos.find((video) => video.hasAttribute("data-audio-master")) ?? videos[0];
  }

  function clampFrame(value) {
    const parsed = Number.parseInt(value, 10);
    if (!Number.isFinite(parsed)) return 0;
    return Math.max(0, Math.min(parsed, modeSpec().frames - 1));
  }

  function frameTime(value) {
    return clampFrame(value) / FPS;
  }

  function formatTime(seconds) {
    const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
    const minutes = Math.floor(safe / 60);
    const remainder = safe - minutes * 60;
    return `${String(minutes).padStart(2, "0")}:${remainder
      .toFixed(2)
      .padStart(5, "0")}`;
  }

  function setStatus(message, tone = "ready") {
    if (!controls.status) return;
    controls.status.textContent = message;
    controls.status.dataset.tone = tone;
  }

  function cueButtons() {
    return [...document.querySelectorAll("#timeline [data-cue], #timeline [data-jump]")].filter(
      (button) => {
      const target = button.dataset.for;
      return !target || target === mode;
      },
    );
  }

  function updateCue() {
    const cues = cueButtons().sort(
      (left, right) =>
        Number(left.dataset.cue ?? left.dataset.jump) -
        Number(right.dataset.cue ?? right.dataset.jump),
    );
    let current = null;
    for (const cue of cues) {
      if (Number(cue.dataset.cue ?? cue.dataset.jump) <= frame) current = cue;
    }
    for (const cue of document.querySelectorAll("#timeline [data-cue], #timeline [data-jump]")) {
      const selected = cue === current;
      cue.classList.toggle("active", selected);
      if (selected) cue.setAttribute("aria-current", "true");
      else cue.removeAttribute("aria-current");
    }
    if (controls.shot) {
      controls.shot.textContent =
        current?.dataset.label ?? current?.textContent?.trim() ?? modeSpec().label;
    }
  }

  function updateReadout() {
    const spec = modeSpec();
    if (controls.seek) {
      controls.seek.min = "0";
      controls.seek.max = String(spec.frames - 1);
      controls.seek.step = "1";
      controls.seek.value = String(frame);
      controls.seek.setAttribute("aria-valuetext", `第 ${frame} 帧`);
    }
    if (controls.frame) controls.frame.textContent = `第 ${frame} 帧 / ${spec.frames - 1}`;
    if (controls.elapsed) controls.elapsed.textContent = formatTime(frame / FPS);
    if (controls.total) controls.total.textContent = formatTime(spec.frames / FPS);
    updateCue();
  }

  function updatePlayControl() {
    if (!controls.play) return;
    controls.play.dataset.state = playing ? "playing" : "paused";
    controls.play.setAttribute("aria-pressed", String(playing));
    controls.play.setAttribute("aria-label", playing ? "暂停同步播放" : "同步播放");
    const label = document.querySelector("#play-text") ?? controls.play.querySelector("[data-play-label]");
    if (label) label.textContent = playing ? "暂停" : frame === modeSpec().frames - 1 ? "重播" : "播放";
  }

  function applySoundPolicy() {
    const master = masterVideo();
    for (const video of document.querySelectorAll("video[data-video]")) {
      video.muted = !soundEnabled || video !== master;
      video.volume = 1;
    }
    if (!controls.sound) return;
    controls.sound.dataset.state = soundEnabled ? "on" : "off";
    controls.sound.setAttribute("aria-pressed", String(soundEnabled));
    controls.sound.setAttribute("aria-label", soundEnabled ? "关闭声音" : "打开声音");
    const label =
      document.querySelector("#sound-text") ?? controls.sound.querySelector("[data-sound-label]");
    if (label) label.textContent = soundEnabled ? "声音开" : "声音关";
  }

  function seekVideos(targetFrame, options = {}) {
    frame = clampFrame(targetFrame);
    const seconds = frameTime(frame);
    for (const video of activeVideos()) {
      if (Math.abs(video.currentTime - seconds) > 0.001) {
        try {
          video.currentTime = seconds;
        } catch (error) {
          // Safari may reject a seek until local file metadata has loaded.
        }
      }
    }
    updateReadout();
    if (options.report !== false) setStatus(`已定位到第 ${frame} 帧`);
  }

  function stopAnimation() {
    if (animationFrame) cancelAnimationFrame(animationFrame);
    animationFrame = 0;
  }

  function pause(options = {}) {
    playGeneration += 1;
    starting = false;
    const master = masterVideo();
    if (playing && master) frame = clampFrame(Math.floor(master.currentTime * FPS + 0.0001));
    for (const video of document.querySelectorAll("video[data-video]")) video.pause();
    playing = false;
    stopAnimation();
    seekVideos(frame, { report: false });
    updatePlayControl();
    if (options.report !== false) setStatus(`已暂停在第 ${frame} 帧`);
  }

  function synchronize() {
    if (!playing) return;
    const master = masterVideo();
    if (!master) {
      pause({ report: false });
      setStatus("当前视图没有可播放视频", "error");
      return;
    }

    frame = clampFrame(Math.floor(master.currentTime * FPS + 0.0001));
    for (const video of activeVideos()) {
      if (video === master || video.seeking) continue;
      if (Math.abs(video.currentTime - master.currentTime) > DRIFT_TOLERANCE_SECONDS) {
        video.currentTime = master.currentTime;
      }
    }
    updateReadout();

    if (master.ended || master.currentTime >= modeSpec().frames / FPS - 1 / FPS) {
      frame = modeSpec().frames - 1;
      pause({ report: false });
      updateReadout();
      setStatus("播放结束，可从头重播");
      return;
    }
    animationFrame = requestAnimationFrame(synchronize);
  }

  async function play() {
    const videos = activeVideos();
    if (!videos.length) {
      setStatus("当前视图没有可播放视频", "error");
      return;
    }
    const attempt = ++playGeneration;
    const attemptedMode = mode;
    starting = true;
    const restarting = frame >= modeSpec().frames - 1;
    if (restarting) seekVideos(0, { report: false });
    applySoundPolicy();
    const target = frameTime(frame);
    for (const video of videos) {
      try {
        video.currentTime = target;
      } catch (error) {
        setStatus("视频元数据仍在读取，请稍后再点播放", "waiting");
        return;
      }
    }

    const outcomes = await Promise.allSettled(videos.map((video) => video.play()));
    if (attempt !== playGeneration || attemptedMode !== mode) {
      for (const video of videos) video.pause();
      return;
    }
    // A second assignment wins over a still-pending end-of-file seek in Chromium/WebKit.
    if (restarting) {
      frame = 0;
      for (const video of videos) video.currentTime = 0;
    }
    starting = false;
    const failures = outcomes.filter((outcome) => outcome.status === "rejected");
    if (failures.length) {
      for (const video of videos) video.pause();
      setStatus("浏览器未能开始播放，请再点一次播放", "error");
      return;
    }
    playing = true;
    updatePlayControl();
    setStatus(`${videos.length} 条视频正在同步播放`, "playing");
    stopAnimation();
    animationFrame = requestAnimationFrame(synchronize);
  }

  function togglePlay() {
    if (playing || starting) pause();
    else void play();
  }

  function setMode(nextMode) {
    if (!MODES[nextMode] || nextMode === mode) return;
    pause({ report: false });
    closeFallbackFilm();
    for (const panel of document.querySelectorAll("[data-panel]")) {
      panel.hidden = panel.dataset.panel !== nextMode;
    }
    for (const item of document.querySelectorAll("[data-for]")) {
      item.hidden = item.dataset.for !== nextMode;
    }
    for (const tab of document.querySelectorAll("[data-mode]")) {
      const selected = tab.dataset.mode === nextMode;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.setAttribute("aria-pressed", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    mode = nextMode;
    frame = modeSpec().previewFrame;
    applySoundPolicy();
    seekVideos(frame, { report: false });
    updatePlayControl();
    setStatus(`已切换到${modeSpec().label}`);
  }

  function closeFallbackFilm() {
    if (!fallbackFilm) return;
    fallbackFilm.classList.remove("fullscreen-fallback");
    document.documentElement.classList.remove("film-open");
    fallbackFilm = null;
  }

  async function openFilm(button) {
    const film = button.closest(".film");
    if (!film) return;
    if (fallbackFilm === film) {
      closeFallbackFilm();
      setStatus(`已返回${modeSpec().label}`);
      return;
    }
    if (document.fullscreenElement === film) {
      await document.exitFullscreen();
      return;
    }
    if (document.webkitFullscreenElement === film && document.webkitExitFullscreen) {
      document.webkitExitFullscreen();
      return;
    }
    const video = film.querySelector("video[data-video]");
    try {
      if (film.requestFullscreen) {
        await film.requestFullscreen();
        return;
      }
      if (video?.webkitEnterFullscreen) {
        video.webkitEnterFullscreen();
        return;
      }
    } catch (error) {
      // A local fallback keeps the demo usable when fullscreen is blocked.
    }
    closeFallbackFilm();
    fallbackFilm = film;
    film.classList.add("fullscreen-fallback");
    document.documentElement.classList.add("film-open");
    setStatus("已放大单个版本，按 Esc 返回");
  }

  function handleTimelineClick(button) {
    const targetMode = button.dataset.for;
    if (targetMode && targetMode !== mode) setMode(targetMode);
    const target = button.dataset.jump ?? button.dataset.cue;
    pause({ report: false });
    seekVideos(target);
  }

  function initializeVideo(video) {
    video.preload = "metadata";
    video.playsInline = true;
    video.setAttribute("playsinline", "");
    video.muted = true;
    video.addEventListener("error", () => {
      const title =
        video.closest(".film")?.querySelector("[data-film-title]")?.textContent?.trim() ??
        video.getAttribute("aria-label");
      setStatus(`${title || "视频"}加载失败，请检查本地媒体文件`, "error");
    });
    video.addEventListener("waiting", () => {
      if (playing) setStatus("正在读取本地视频…", "waiting");
    });
    video.addEventListener("playing", () => {
      if (playing) setStatus(`${activeVideos().length} 条视频正在同步播放`, "playing");
    });
    video.addEventListener(
      "loadedmetadata",
      () => {
        if (activeVideos().includes(video)) seekVideos(frame, { report: false });
      },
      { once: true },
    );
  }

  function initialize() {
    document.querySelectorAll("video[data-video]").forEach(initializeVideo);
    for (const panel of document.querySelectorAll("[data-panel]")) {
      panel.hidden = panel.dataset.panel !== mode;
    }
    for (const item of document.querySelectorAll("[data-for]")) {
      item.hidden = item.dataset.for !== mode;
    }
    for (const tab of document.querySelectorAll("[data-mode]")) {
      const selected = tab.dataset.mode === mode;
      tab.classList.toggle("active", selected);
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-selected", String(selected));
      tab.setAttribute("aria-pressed", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    frame = modeSpec().previewFrame;
    applySoundPolicy();
    seekVideos(frame, { report: false });
    updateReadout();
    updatePlayControl();
    setStatus("四版素材已就绪，声音默认关闭");
  }

  document.addEventListener("click", (event) => {
    const modeButton = event.target.closest("[data-mode]");
    if (modeButton) return setMode(modeButton.dataset.mode);

    const filmButton = event.target.closest("[data-open-film]");
    if (filmButton) return void openFilm(filmButton);

    const jumpButton = event.target.closest("#timeline [data-jump], #timeline [data-cue]");
    if (jumpButton) handleTimelineClick(jumpButton);
  });

  controls.play?.addEventListener("click", togglePlay);
  controls.sound?.addEventListener("click", () => {
    soundEnabled = !soundEnabled;
    applySoundPolicy();
    setStatus(soundEnabled ? "声音已打开，仅播放一条音轨" : "声音已关闭");
  });
  controls.back?.addEventListener("click", () => {
    pause({ report: false });
    seekVideos(frame - 1);
  });
  controls.next?.addEventListener("click", () => {
    pause({ report: false });
    seekVideos(frame + 1);
  });
  controls.seek?.addEventListener("input", (event) => {
    const targetFrame = event.target.value;
    pause({ report: false });
    seekVideos(targetFrame, { report: false });
  });
  controls.seek?.addEventListener("change", () => setStatus(`已定位到第 ${frame} 帧`));

  document.addEventListener("keydown", (event) => {
    const editable = event.target.matches("input, textarea, select, [contenteditable='true']");
    if (event.key === "Escape" && fallbackFilm) {
      closeFallbackFilm();
      setStatus(`已返回${modeSpec().label}`);
      return;
    }
    const selectedTab = event.target.closest("[data-mode]");
    if (selectedTab && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const tabs = [...document.querySelectorAll("[data-mode]")];
      const index = tabs.indexOf(selectedTab);
      let nextIndex = index;
      if (event.key === "ArrowLeft") nextIndex = (index - 1 + tabs.length) % tabs.length;
      if (event.key === "ArrowRight") nextIndex = (index + 1) % tabs.length;
      if (event.key === "Home") nextIndex = 0;
      if (event.key === "End") nextIndex = tabs.length - 1;
      tabs[nextIndex].focus();
      setMode(tabs[nextIndex].dataset.mode);
      return;
    }
    if (editable && event.target !== controls.seek) return;
    if (event.target.closest("button, a") && ["Space", "Enter"].includes(event.code)) return;
    if (event.code === "Space") {
      event.preventDefault();
      togglePlay();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      pause({ report: false });
      seekVideos(frame - 1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      pause({ report: false });
      seekVideos(frame + 1);
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && playing) pause({ report: false });
  });
  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement) setStatus(`已返回${modeSpec().label}`);
  });
  document.addEventListener("webkitfullscreenchange", () => {
    if (!document.webkitFullscreenElement) setStatus(`已返回${modeSpec().label}`);
  });

  initialize();
})();
