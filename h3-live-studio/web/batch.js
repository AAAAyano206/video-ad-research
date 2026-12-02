(() => {
  "use strict";
  const el = (id) => document.getElementById(id);
  const terminal = new Set(["failed", "succeeded", "interrupted"]);
  const names = { queued: "排队中", running: "制作中", failed: "失败", succeeded: "已完成", interrupted: "已中断" };
  const pendingKey = "h3-batch:pending";
  let current = null, manifest = null, activeVariant = null, mode = "master", timer, submitting = false, selectedId = null;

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
    el("error").textContent = value;
    el("error").hidden = !value;
  }
  function setLink(id, href) {
    const link = el(id);
    link.hidden = !href;
    if (href) link.href = href; else link.removeAttribute("href");
  }
  function selectMedia(nextMode, index) {
    mode = nextMode;
    if (index !== undefined) activeVariant = index;
    const item = manifest?.variants[activeVariant || 0];
    const url = mode === "master" ? current?.media.master_url : item ? variantUrl(item) : null;
    const player = el("player");
    if (url !== player.dataset.src) {
      player.pause();
      if (url) { player.src = url; player.dataset.src = url; }
      else { player.removeAttribute("src"); delete player.dataset.src; }
      player.load();
    }
    player.hidden = !url;
    el("empty").hidden = !!url;
    el("show-master").setAttribute("aria-pressed", mode === "master");
    el("show-variant").setAttribute("aria-pressed", mode === "variant");
    el("show-variant").disabled = !item;
    el("video-title").textContent = mode === "variant" && item ? "第 " + (activeVariant + 1) + " 条　" + (item.title || "订单成片") : url ? "本批 H3 母版" : "等待本批母版";
    el("video-detail").textContent = mode === "variant" && item ? variantDetail(item) : current ? "母版种子 " + current.options.seed + "　·　ModelArts / MiniMax H3" : "母版和订单视频均取自实际运行结果。";
    setLink("download-one", url ? url + "?download=1" : null);
    for (const li of el("orders").children) li.classList.toggle("selected", mode === "variant" && li.dataset.id === item?.id);
  }
  function variantUrl(item) {
    return "/jobs/" + current.id + "/variants/" + encodeURIComponent(item.id);
  }
  function variantDetail(item) {
    const ranges = (item.source_ranges || []).map(([start,end]) => start + "–" + end).join("、");
    return [item.seconds + " 秒", ranges ? "取自母版 " + ranges + " 秒" : null].filter(Boolean).join("　·　");
  }
  function showOrders() {
    const list = el("orders"); list.replaceChildren();
    const items = manifest?.variants || [];
    el("order-count").textContent = items.length ? items.length + " 条" : "";
    const passed = items.filter((item) => item.quality?.technical_pass).length;
    const blocked = items.filter((item) => item.quality?.business_status === "blocked").length;
    el("order-info").textContent = items.length ? `技术核验 ${passed}/${items.length}　·　业务待审 ${items.filter((item) => item.quality?.business_status === "pending_review").length}　·　业务拦截 ${blocked}` : "导出完成后可逐条播放，或下载整批视频。";
    items.forEach((item, index) => {
      const li = document.createElement("li"); li.dataset.id = item.id;
      const pick = document.createElement("button"); pick.type = "button";
      const name = document.createElement("b"); name.textContent = String(index + 1).padStart(2,"0") + "　" + (item.title || "派生成片");
      const detail = document.createElement("small"); detail.textContent = variantDetail(item);
      pick.append(name,detail); pick.onclick = () => selectMedia("variant", index);
      const link = document.createElement("a"); link.href = variantUrl(item) + "?download=1"; link.download = item.id + ".mp4"; link.textContent = "下载";
      li.append(pick,link); list.append(li);
    });
  }
  function setBusy() {
    el("make").disabled = submitting || Boolean(current && !terminal.has(current.status));
  }
  function showJob(job) {
    if (job?.options.mode !== "prompt50") throw new Error("该记录属于单镜头替换工作台");
    if (current?.id !== job.id) { manifest = null; activeVariant = 0; mode = "master"; }
    current = job; selectedId = job.id;
    el("job-live").hidden = false;
    el("job-id").textContent = job.id;
    el("state").textContent = names[job.status] || job.status;
    el("retry").hidden = !["failed","interrupted"].includes(job.status);
    el("progress").max = job.options.count;
    const progress = job.events.reduce((v, e) => Number.isInteger(e.completed) ? Math.max(v,e.completed) : v, 0);
    el("progress").value = job.status === "succeeded" ? job.options.count : progress;
    el("stage").textContent = job.message;
    el("events").replaceChildren(...job.events.slice(-12).reverse().map((event) => {
      const li = document.createElement("li"); li.textContent = new Date(event.at).toLocaleTimeString("zh-CN",{hour12:false}) + "　" + event.message; return li;
    }));
    setLink("manifest", job.media.receipt_url ? job.media.receipt_url + "?download=1" : null);
    setLink("bundle", job.media.bundle_url ? job.media.bundle_url + "?download=1" : null);
    if (!manifest) showOrders();
    selectMedia(mode);
    setBusy();
  }
  async function readJob(id, syncForm = false) {
    const data = await request("/api/jobs/" + encodeURIComponent(id));
    if (selectedId !== id) return;
    const job = data.job;
    showJob(job);
    if (syncForm) {
      el("prompt").value = job.options.prompt; el("count").value = job.options.count; el("seed").value = job.options.seed;
    }
    if (job.media.receipt_url && !manifest) {
      const read = await request(job.media.receipt_url);
      if (selectedId !== id) return;
      manifest = read; showOrders(); selectMedia(mode);
    }
    clearTimeout(timer);
    if (!terminal.has(job.status)) timer = setTimeout(() => poll(id), 1000);
  }
  async function poll(id) {
    if (selectedId !== id) return;
    try { await readJob(id); errorText(); }
    catch (err) {
      if (selectedId === id) { errorText(err.message + "。正在重连此批次。"); timer = setTimeout(() => poll(id), 3000); }
    }
  }
  function remember(id) {
    selectedId = id;
    const u = new URL(location.href); u.searchParams.set("job", id);
    history.replaceState(null, "", u); localStorage.setItem("h3-batch:latest", id);
  }
  async function historyList() {
    const list = (await request("/api/jobs")).jobs.filter((j) => j.options.mode === "prompt50");
    const select = el("history"); select.replaceChildren(new Option("选择已提交的批次", ""));
    for (const job of list) {
      const label = new Date(job.created_at).toLocaleString("zh-CN",{month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit"});
      select.add(new Option(label + "　" + job.options.count + " 条 · " + names[job.status], job.id));
    }
    select.value = selectedId || ""; return list;
  }
  async function submit(payload) {
    submitting = true; setBusy(); errorText();
    sessionStorage.setItem(pendingKey, JSON.stringify(payload));
    try {
      const data = await request("/api/jobs", { method:"POST", headers:{"Content-Type":"application/json"},body:JSON.stringify(payload) });
      sessionStorage.removeItem(pendingKey);
      clearTimeout(timer); remember(data.job.id); showJob(data.job);
      await historyList(); await readJob(data.job.id);
    } catch (err) {
      if (err.status >= 400 && err.status < 500) sessionStorage.removeItem(pendingKey);
      errorText(err.message + (sessionStorage.getItem(pendingKey) ? "。再次提交可用同一请求号重连。" : ""));
    } finally { submitting = false; setBusy(); }
  }
  el("batch-form").addEventListener("submit", async (e) => {
    e.preventDefault(); if (submitting || (current && !terminal.has(current.status))) return;
    const pending = sessionStorage.getItem(pendingKey);
    const payload = pending ? JSON.parse(pending) : {mode:"prompt50", prompt:el("prompt").value.trim(), count:Number(el("count").value),seed:Number(el("seed").value),request_id:crypto.randomUUID()};
    await submit(payload);
  });
  el("history").addEventListener("change", async (e) => {
    if (!e.target.value) return;
    clearTimeout(timer); const id = e.target.value; remember(id);
    try { await readJob(id,true); errorText(); } catch(err) { errorText(err.message); }
  });
  el("show-master").onclick = () => selectMedia("master");
  el("show-variant").onclick = () => selectMedia("variant", activeVariant || 0);
  el("retry").onclick = async () => {
    if (!current) return;
    const id = current.id;
    el("retry").disabled = true;
    try {
      await request("/api/jobs/" + id + "/resume", { method:"POST" });
      await readJob(id); errorText();
    } catch(err) { errorText(err.message); }
    finally { el("retry").disabled = false; }
  };
  (async () => {
    try {
      const pending = sessionStorage.getItem(pendingKey);
      if (pending) { await submit(JSON.parse(pending)); return; }
      const list = await historyList();
      const id = new URL(location.href).searchParams.get("job") || list[0]?.id;
      if (id) { remember(id); el("history").value = id; await readJob(id,true); }
    } catch(err) { errorText(err.message); }
  })();
})();
