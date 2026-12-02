(() => {
  "use strict";

  const el = (id) => document.getElementById(id);
  const terminal = new Set(["failed", "succeeded", "interrupted"]);
  const statusNames = { queued: "排队中", running: "制作中", failed: "失败", succeeded: "已完成", interrupted: "已中断" };
  const attributes = ["vehicle", "paint", "environment"];
  const pendingKey = "h3-story:pending";
  const master = el("master-player");
  const variant = el("variant-player");
  let current = null, manifest = null, selectedId = null, activeIndex = 0;
  let sample = false, linked = false, submitting = false, timer;

  async function request(url, options) {
    const res = await fetch(url, { cache: "no-store", ...options });
    const data = await res.json();
    if (!res.ok) {
      const error = new Error(data.error || "无法读取任务");
      error.status = res.status;
      throw error;
    }
    return data;
  }

  function errorText(value = "") {
    const message = el(sample ? "sample-error" : "error");
    message.textContent = value;
    message.hidden = !value;
  }

  function setLink(id, href) {
    const link = el(id);
    link.hidden = !href;
    if (href) link.href = href;
    else link.removeAttribute("href");
  }

  function setMedia(player, placeholder, url) {
    if (url !== player.getAttribute("src")) {
      player.pause();
      if (url) player.src = url;
      else player.removeAttribute("src");
      player.load();
    }
    player.hidden = !url;
    el(placeholder).hidden = Boolean(url);
  }

  function attribute(item, name) {
    const value = item[name];
    return typeof value === "string" ? value : value?.label || "";
  }

  function variantName(item) {
    if (manifest?.version === 2) {
      const values = attributes.map((name) => attribute(item, name)).filter(Boolean);
      if (values.length) return values.join(" / ");
    }
    return item.title || "画面变体";
  }

  function variantUrl(item) {
    return sample ? "/sample/" + item.file : "/jobs/" + current.id + "/variants/" + encodeURIComponent(item.id);
  }

  function variantDetail(item) {
    if (manifest?.version !== 2) {
      const ranges = (item.source_ranges || []).map(([start, end]) => start + "–" + end).join("、");
      return [item.seconds + " 秒", ranges && "取自母版 " + ranges + " 秒"].filter(Boolean).join("，");
    }
    const details = [Number.isFinite(item.seconds) ? item.seconds + " 秒" : null];
    if (item.quality?.technical_pass === true) details.push("技术核验通过");
    if (item.quality?.technical_pass === false) details.push("技术核验未过");
    if (item.quality?.business_status === "pending_review") details.push("效果待审");
    if (item.quality?.business_status === "blocked") details.push("未达到订单要求");
    if (item.quality?.business_status === "approved") details.push("业务已签收");
    return details.filter(Boolean).join("，");
  }

  function canSync() {
    return manifest?.version === 2 && Boolean(master.getAttribute("src") && variant.getAttribute("src"));
  }

  function updateSyncButton() {
    const control = el("compare-play");
    control.disabled = !canSync();
    control.textContent = linked ? "暂停对照" : "同步播放";
    control.setAttribute("aria-pressed", String(linked));
  }

  function stopComparison() {
    linked = false;
    master.pause();
    variant.pause();
    updateSyncButton();
  }

  function at(player, seconds) {
    if (!Number.isFinite(seconds)) return;
    const source = player.getAttribute("src");
    if (!source) return;
    const applyTime = () => {
      if (player.getAttribute("src") === source) {
        const target = Math.max(0, Math.min(seconds, player.duration));
        if (Math.abs(player.currentTime - target) > 0.004) player.currentTime = target;
      }
    };
    if (player.readyState > 0) applyTime();
    else player.addEventListener("loadedmetadata", applyTime, { once: true });
  }

  function selectMedia(index = activeIndex) {
    const sameSecond = master.currentTime;
    const item = manifest?.variants[index];
    const masterUrl = sample ? "/sample/master.mp4" : current?.media?.master_url || null;
    const selectedUrl = item ? variantUrl(item) : null;
    if (masterUrl !== master.getAttribute("src") || selectedUrl !== variant.getAttribute("src")) {
      stopComparison();
    }
    activeIndex = index;
    setMedia(master, "master-empty", masterUrl);
    setMedia(variant, "variant-empty", selectedUrl);
    if (selectedUrl && canSync()) at(variant, sameSecond);
    el("variant-title").textContent = item ? variantName(item) : "画面变体";
    el("variant-detail").textContent = item ? variantDetail(item) : "";
    const seed = manifest?.seed ?? current?.options.seed;
    el("master-detail").textContent = masterUrl ? "ModelArts / 原 H3" + (Number.isInteger(seed) ? "，种子 " + seed : "") : "";
    setLink("download-master", masterUrl ? masterUrl + "?download=1" : null);
    setLink("download-one", selectedUrl ? selectedUrl + "?download=1" : null);
    for (const row of el("orders").children) {
      const selected = row.dataset.id === item?.id;
      row.classList.toggle("selected", selected);
      row.querySelector("button").setAttribute("aria-pressed", String(selected));
    }
    updateSyncButton();
  }

  function drawStory() {
    const data = manifest?.version === 2 && manifest.story;
    el("story-panel").hidden = !data;
    const timeline = el("story-beats");
    timeline.replaceChildren();
    if (!data) return;
    el("story-label").textContent = typeof data === "string" ? data : data.summary || data.title || "";
    for (const beat of data.beats || []) {
      const entry = document.createElement("li");
      const marker = document.createElement(Number.isFinite(beat.start) ? "button" : "span");
      marker.textContent = beat.label || beat.description || beat;
      if (Number.isFinite(beat.start)) {
        marker.type = "button";
        const timing = document.createElement("small");
        timing.textContent = Number.isFinite(beat.end) ? `${beat.start}–${beat.end} 秒` : `${beat.start} 秒`;
        marker.append(timing);
        marker.addEventListener("click", () => {
          stopComparison();
          at(master, beat.start);
          at(variant, beat.start);
        });
      }
      entry.append(marker);
      timeline.append(entry);
    }
  }

  function drawFilters() {
    const items = manifest?.variants || [];
    const visible = manifest?.version === 2 && items.length > 0;
    el("variant-filters").hidden = !visible;
    if (!visible) return;
    for (const name of attributes) {
      const select = el(name + "-filter");
      const choices = [...new Set(items.map((item) => attribute(item, name)).filter(Boolean))];
      select.replaceChildren(new Option("全部", ""), ...choices.map((value) => new Option(value, value)));
    }
  }

  function drawOrders() {
    const list = el("orders");
    list.replaceChildren();
    const items = manifest?.variants || [];
    const choices = Object.fromEntries(attributes.map((name) => [name, el(name + "-filter").value]));
    let shown = 0;
    items.forEach((item, index) => {
      if (manifest?.version === 2 && attributes.some((name) => choices[name] && choices[name] !== attribute(item, name))) return;
      shown += 1;
      const row = document.createElement("li");
      row.dataset.id = item.id;
      const pick = document.createElement("button");
      pick.type = "button";
      const title = document.createElement("b");
      title.textContent = String(index + 1).padStart(2, "0") + "　" + variantName(item);
      const detail = document.createElement("small");
      detail.textContent = variantDetail(item);
      pick.append(title, detail);
      pick.addEventListener("click", () => {
        selectMedia(index);
        el("compare-media").scrollIntoView({ block: "nearest" });
      });
      const link = document.createElement("a");
      link.href = variantUrl(item) + "?download=1";
      link.download = item.id + ".mp4";
      link.textContent = "下载";
      link.setAttribute("aria-label", "下载第 " + (index + 1) + " 条");
      row.append(pick, link);
      list.append(row);
    });
    el("filter-result").textContent = shown ? `显示 ${shown} / ${items.length} 条` : "没有符合条件的变体";
    selectMedia();
  }

  function setManifest(value) {
    manifest = value;
    const items = value?.variants || [];
    el("order-count").textContent = items.length ? items.length + " 条" : "";
    const passed = items.filter((item) => item.quality?.technical_pass === true).length;
    const pending = items.filter((item) => item.quality?.business_status === "pending_review").length;
    const blocked = items.filter((item) => item.quality?.business_status === "blocked").length;
    const notes = [];
    if (value?.version === 2) {
      if (Number.isInteger(value.h3_requests)) notes.push("母版 H3 作业 " + value.h3_requests + " 次");
      if (Number.isInteger(value.variant_h3_requests)) notes.push("变体 H3 作业 " + value.variant_h3_requests + " 次");
      if (value.story?.timeline_verified === true) notes.push("母版参考轨迹已核对");
      if (value.story?.source === "shared_template") notes.push("派生按停车绕拍模板");
    }
    if (items.length) notes.push(`技术核验 ${passed}/${items.length}`, `业务待审 ${pending}`, `拦截 ${blocked}`);
    el("order-info").textContent = notes.join("　") || "完成后可按车型、车色或环境筛选，并逐条对照母版。";
    el("compare-note").textContent = value?.version === 1
      ? "历史包装批次。母版和各条成片可独立播放。"
      : "选择一条变体，在同一秒查看车身、漆色、环境和剧情动作。";
    drawStory();
    drawFilters();
    drawOrders();
  }

  function setBusy() {
    el("make").disabled = submitting || Boolean(current && !terminal.has(current.status));
  }

  function showJob(job) {
    if (job?.options.mode !== "prompt50") throw new Error("该记录属于单镜头替换工作台");
    const changed = current?.id !== job.id;
    current = job;
    selectedId = job.id;
    if (changed) {
      activeIndex = 0;
      setManifest(null);
    }
    el("job-live").hidden = false;
    el("job-id").textContent = job.id;
    el("state").textContent = statusNames[job.status] || job.status;
    el("retry").hidden = !["failed", "interrupted"].includes(job.status);
    el("progress").max = job.options.count;
    const progress = job.events.reduce((count, event) => {
      const completed = event.done ?? event.completed;
      return Number.isInteger(completed) ? Math.max(count, completed) : count;
    }, 0);
    el("progress").value = job.status === "succeeded" ? job.options.count : progress;
    el("stage").textContent = job.message;
    el("events").replaceChildren(...job.events.slice(-12).reverse().map((event) => {
      const row = document.createElement("li");
      row.textContent = new Date(event.at).toLocaleTimeString("zh-CN", { hour12: false }) + "　" + event.message;
      return row;
    }));
    setLink("manifest", job.media.receipt_url ? job.media.receipt_url + "?download=1" : null);
    setLink("bundle", job.media.bundle_url ? job.media.bundle_url + "?download=1" : null);
    selectMedia();
    setBusy();
  }

  async function readJob(id, syncForm = false) {
    const data = await request("/api/jobs/" + encodeURIComponent(id));
    if (selectedId !== id) return;
    const job = data.job;
    showJob(job);
    if (syncForm) {
      el("prompt").value = job.options.prompt;
      el("count").value = job.options.count;
      el("seed").value = job.options.seed;
    }
    if (job.media.receipt_url && !manifest) {
      const read = await request(job.media.receipt_url);
      if (selectedId !== id) return;
      setManifest(read);
    }
    clearTimeout(timer);
    if (!terminal.has(job.status)) timer = setTimeout(() => poll(id), 1000);
  }

  async function poll(id) {
    if (selectedId !== id) return;
    try {
      await readJob(id);
      errorText();
    } catch (error) {
      if (selectedId === id) {
        errorText(error.message + "。正在重新连接此批次。");
        timer = setTimeout(() => poll(id), 3000);
      }
    }
  }

  function remember(id) {
    selectedId = id;
    const url = new URL(location.href);
    url.searchParams.set("job", id);
    history.replaceState(null, "", url);
  }

  async function historyList() {
    const list = (await request("/api/jobs")).jobs.filter((job) => job.options.mode === "prompt50");
    const select = el("history");
    select.replaceChildren(new Option("选择已提交的批次", ""));
    for (const job of list) {
      const date = new Date(job.created_at).toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
      const type = job.options.version === 2 ? "剧情派生" : "历史批次";
      select.add(new Option(`${date}　${type}，${job.options.count} 条，${statusNames[job.status]}`, job.id));
    }
    select.value = selectedId || "";
    return list;
  }

  async function submit(payload) {
    submitting = true;
    setBusy();
    errorText();
    sessionStorage.setItem(pendingKey, JSON.stringify(payload));
    try {
      const data = await request("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      sessionStorage.removeItem(pendingKey);
      clearTimeout(timer);
      remember(data.job.id);
      showJob(data.job);
      await historyList();
      await readJob(data.job.id);
    } catch (error) {
      if (error.status >= 400 && error.status < 500) sessionStorage.removeItem(pendingKey);
      errorText(error.message + (sessionStorage.getItem(pendingKey) ? "。再次提交会用同一请求号重新连接。" : ""));
    } finally {
      submitting = false;
      setBusy();
    }
  }

  el("batch-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitting || (current && !terminal.has(current.status))) return;
    const pending = sessionStorage.getItem(pendingKey);
    const payload = pending ? JSON.parse(pending) : {
      mode: "prompt50",
      version: 2,
      prompt: el("prompt").value.trim(),
      count: Number(el("count").value),
      seed: Number(el("seed").value),
      request_id: crypto.randomUUID(),
    };
    await submit(payload);
  });

  el("history").addEventListener("change", async (event) => {
    const id = event.target.value;
    if (!id) return;
    clearTimeout(timer);
    remember(id);
    try {
      await readJob(id, true);
      errorText();
    } catch (error) {
      errorText(error.message);
    }
  });

  el("retry").addEventListener("click", async () => {
    if (!current) return;
    const id = current.id;
    el("retry").disabled = true;
    try {
      await request("/api/jobs/" + id + "/resume", { method: "POST" });
      await readJob(id);
      errorText();
    } catch (error) {
      errorText(error.message);
    } finally {
      el("retry").disabled = false;
    }
  });

  for (const name of attributes) el(name + "-filter").addEventListener("change", drawOrders);
  el("compare-play").addEventListener("click", async () => {
    const feedback = el("play-feedback");
    feedback.hidden = true;
    if (linked) {
      stopComparison();
      return;
    }
    if (!canSync()) return;
    if (master.ended || variant.ended) at(master, 0);
    at(variant, master.currentTime);
    variant.muted = true;
    linked = true;
    updateSyncButton();
    try {
      await Promise.all([master.play(), variant.play()]);
    } catch {
      if (!linked) return;
      stopComparison();
      feedback.textContent = "浏览器无法同时播放两个视频，可在两个播放器分别拖到同一时点。";
      feedback.hidden = false;
    }
  });

  [master, variant].forEach((player) => {
    player.addEventListener("pause", () => {
      if (linked && player.paused) stopComparison();
    });
    player.addEventListener("ended", () => {
      if (linked) stopComparison();
    });
  });
  master.addEventListener("seeking", () => {
    if (canSync()) at(variant, master.currentTime);
  });
  master.addEventListener("timeupdate", () => {
    if (linked && !variant.seeking && Math.abs(variant.currentTime - master.currentTime) > 0.3) {
      at(variant, master.currentTime);
    }
  });

  async function loadSample(variantId) {
    sample = true;
    el("brief-panel").hidden = true;
    el("workspace").classList.add("replay");
    el("sample-note").hidden = false;
    el("sample-link").hidden = true;
    el("history").closest("label").hidden = true;
    const saved = await request("/sample/manifest.json");
    setManifest(saved);
    const index = saved.variants.findIndex(item => item.id === variantId);
    if (index >= 0) selectMedia(index);
    setLink("manifest", "/sample/manifest.json");
    setLink("bundle", "/sample-batch.zip");
  }

  (async () => {
    try {
      const params = new URL(location.href).searchParams;
      if (params.get("sample") === "1") {
        await loadSample(params.get("variant"));
        return;
      }
      const pending = sessionStorage.getItem(pendingKey);
      if (pending) {
        await submit(JSON.parse(pending));
        return;
      }
      const list = await historyList();
      const id = params.get("job") || list.find((job) => job.options.version === 2)?.id;
      if (id) {
        remember(id);
        el("history").value = id;
        await readJob(id, true);
      }
    } catch (error) {
      errorText(error.message);
    }
  })();
})();
