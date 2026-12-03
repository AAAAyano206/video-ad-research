"use strict";

const categories = window.AUTOMOTIVE_DEMO_CATALOG?.categories;
const byId = (id) => document.getElementById(id);
const pageSize = 12;

if (!categories?.length) {
  byId("catalog-status").textContent = "未找到本地影片清单。请把整个演示文件夹复制到新电脑，再双击 index.html。";
} else {
  startWorkbench();
}

function startWorkbench() {
  const categoryList = byId("category-list");
  const master = byId("master-video");
  const variant = byId("variant-video");
  const videos = [master, variant];
  const seek = byId("shared-seek");
  const search = byId("variant-search");
  const gallery = byId("gallery");
  const status = byId("playback-status");
  const pendingSeeks = new WeakMap();
  const previousVariant = byId("previous-variant");
  const nextVariant = byId("next-variant");
  const previousPage = byId("previous-page");
  const nextPage = byId("next-page");
  let category;
  let activeIndex = 0;
  let galleryPage = 0;
  let playingTogether = false;
  let playAttempt = 0;

  function showStatus(message = "") {
    status.textContent = message;
    status.hidden = !message;
  }

  function stopBoth() {
    playAttempt += 1;
    playingTogether = false;
    videos.forEach((video) => video.pause());
  }

  function mediaDuration(video) {
    return Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 6;
  }

  function position(video, second) {
    if (video.readyState === 0) {
      pendingSeeks.set(video, second);
    } else {
      video.currentTime = Math.max(0, Math.min(mediaDuration(video), second));
    }
  }

  function displayTime(second = master.currentTime) {
    const duration = mediaDuration(master);
    seek.max = String(duration);
    seek.value = String(Math.min(duration, second));
    byId("clock").textContent = second.toFixed(2) + " / " + duration.toFixed(2) + " 秒";
  }

  function seekBoth(second) {
    stopBoth();
    videos.forEach((video) => position(video, second));
    displayTime(second);
  }

  function setFilm(video, film, link, second = 0) {
    pendingSeeks.set(video, second);
    video.poster = film.poster;
    video.src = film.video;
    link.href = film.video;
  }

  async function playBoth() {
    const attempt = ++playAttempt;
    showStatus();
    playingTogether = true;
    const second = master.ended ? 0 : master.currentTime;
    position(master, second);
    position(variant, second);
    const results = await Promise.allSettled(videos.map((video) => video.play()));
    if (attempt === playAttempt && results.some((result) => result.status === "rejected")) {
      stopBoth();
      showStatus("自动同步播放未启动。可用播放器自己的播放按钮，或重新点击同步播放。");
    }
  }

  function visibleVariants() {
    const term = search.value.trim().toLocaleLowerCase();
    return category.variants
      .map((film, index) => ({ film, index }))
      .filter(({ film, index }) =>
        [film.label, film.id, String(index + 1).padStart(3, "0")]
          .some((value) => value.toLocaleLowerCase().includes(term)),
      );
  }

  function updateThumbnailSelection() {
    for (const button of gallery.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.variant) === activeIndex));
    }
  }

  function renderGallery() {
    const matches = visibleVariants();
    const pages = Math.max(1, Math.ceil(matches.length / pageSize));
    galleryPage = Math.max(0, Math.min(galleryPage, pages - 1));
    const start = galleryPage * pageSize;
    const shown = matches.slice(start, start + pageSize);
    const tiles = shown.map(({ film, index }) => {
      const button = document.createElement("button");
      const thumbnail = document.createElement("img");
      const caption = document.createElement("span");
      button.className = "thumb";
      button.type = "button";
      button.dataset.variant = String(index);
      thumbnail.src = film.poster;
      thumbnail.alt = "";
      thumbnail.loading = "lazy";
      thumbnail.decoding = "async";
      caption.textContent = String(index + 1).padStart(3, "0") + " · " + film.label;
      button.append(thumbnail, caption);
      button.addEventListener("click", () => selectVariant(index));
      return button;
    });
    gallery.replaceChildren(...tiles);
    updateThumbnailSelection();
    byId("no-results").hidden = Boolean(matches.length);
    byId("gallery-count").textContent = matches.length
      ? "显示 " + (start + 1) + "–" + (start + shown.length) + " / " + matches.length + " 条"
      : "0 条";
    byId("pagination").hidden = pages < 2;
    previousPage.disabled = galleryPage === 0;
    nextPage.disabled = galleryPage === pages - 1;
    byId("page-number").textContent = (galleryPage + 1) + " / " + pages;
  }

  function showReceipt(film) {
    const note = byId("variant-note");
    const receipt = byId("receipt");
    note.hidden = !film.note;
    note.textContent = film.note || "";
    const fields = [
      ["样片编号", film.id],
      ["Hypit 作业", typeof film.receipt === "string" ? film.receipt : film.receipt?.hypit_build_id],
      ["文件 SHA-256", film.sha256 || film.receipt?.file_sha256],
    ];
    receipt.replaceChildren();
    for (const [label, value] of fields) {
      if (!value) continue;
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = value;
      receipt.append(term, description);
    }
    receipt.hidden = !receipt.childElementCount;
  }

  function selectVariant(index, second = master.currentTime) {
    stopBoth();
    showStatus();
    activeIndex = index;
    const film = category.variants[index];
    byId("variant-title").textContent = film.label;
    variant.setAttribute("aria-label", film.label);
    setFilm(variant, film, byId("variant-file"), second);
    previousVariant.disabled = index === 0;
    nextVariant.disabled = index === category.variants.length - 1;
    showReceipt(film);
    const visibleIndex = visibleVariants().findIndex((match) => match.index === index);
    if (visibleIndex >= 0 && Math.floor(visibleIndex / pageSize) !== galleryPage) {
      galleryPage = Math.floor(visibleIndex / pageSize);
      renderGallery();
    } else {
      updateThumbnailSelection();
    }
  }

  function selectCategory(selection) {
    category = selection;
    galleryPage = 0;
    search.value = "";
    for (const button of categoryList.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.category === category.id));
    }
    byId("category-english").textContent = category.englishLabel;
    byId("category-title").textContent = category.label;
    byId("category-scope").textContent = category.scope;
    byId("category-count").textContent = "1 条母版 · " + category.variants.length + " 条实片";
    byId("category-detail").textContent = category.detail;
    setFilm(master, category.master, byId("master-file"));
    selectVariant(0, 0);
    renderGallery();
    displayTime(0);
  }

  for (const video of videos) {
    video.addEventListener("loadedmetadata", () => {
      if (pendingSeeks.has(video)) {
        position(video, pendingSeeks.get(video));
        pendingSeeks.delete(video);
      }
      if (video === master) displayTime();
    });
    video.addEventListener("error", () => {
      showStatus("无法播放此视频。请确认媒体文件夹完整，再用当前版 Chrome、Edge 或 Safari 打开。");
    });
  }
  master.addEventListener("timeupdate", () => {
    displayTime();
    if (playingTogether && variant.readyState >= 2 && Math.abs(variant.currentTime - master.currentTime) > .1) {
      position(variant, master.currentTime);
    }
  });
  master.addEventListener("ended", () => {
    if (playingTogether) stopBoth();
  });

  search.addEventListener("input", () => {
    galleryPage = 0;
    renderGallery();
  });
  previousVariant.addEventListener("click", () => selectVariant(activeIndex - 1));
  nextVariant.addEventListener("click", () => selectVariant(activeIndex + 1));
  previousPage.addEventListener("click", () => {
    galleryPage -= 1;
    renderGallery();
  });
  nextPage.addEventListener("click", () => {
    galleryPage += 1;
    renderGallery();
  });
  byId("play-both").addEventListener("click", playBoth);
  byId("pause-both").addEventListener("click", stopBoth);
  seek.addEventListener("input", () => seekBoth(Number(seek.value)));
  for (const button of document.querySelectorAll("[data-time]")) {
    button.addEventListener("click", () => seekBoth(Number(button.dataset.time)));
  }

  for (const item of categories) {
    const button = document.createElement("button");
    const name = document.createElement("span");
    const count = document.createElement("span");
    button.type = "button";
    button.className = "category-button";
    button.dataset.category = item.id;
    name.textContent = item.label;
    count.className = "nav-count";
    count.textContent = item.variants.length + " 条";
    button.append(name, count);
    button.addEventListener("click", () => selectCategory(item));
    categoryList.append(button);
  }
  const total = categories.reduce((count, item) => count + item.variants.length, 0);
  byId("collection-count").textContent = categories.length + " 类 · " + total + " 条变体实片";
  selectCategory(categories[0]);
  byId("catalog-status").hidden = true;
  byId("workbench").hidden = false;
}
