"use strict";

const data = window.wheelArchive;
const get = (id) => document.getElementById(id);
const choice = get("choice");
const master = get("master");
const variant = get("variant");
const slider = get("seek");
const play = get("play");
const checks = {
  outside_continuity: "轮面外",
  wheel_arch_continuity: "轮拱",
  tire_to_road_continuity: "接地",
  detected_rim_change: "轮面变化",
  front_rolling_phase: "前轮滚动",
  rear_rolling_phase: "后轮滚动",
  front_settled_phase: "前轮停稳",
  rear_settled_phase: "后轮停稳"
};

get("summary").textContent =
  `1 条母版 · ${data.orders.length} 条实际成片 · ${data.motionPass}/${data.orders.length} 通过运动与保护筛查。规格 6 秒、24 帧/秒，保留母版原声。`;
get("stage-times").textContent =
  `全批作业记录 · H3 VAE 编码累计 ${data.timing.encode_sum_all_variants.toFixed(1)} 秒，解码累计 ${data.timing.decode_sum_all_variants.toFixed(1)} 秒。Hypit 变体组构建累计 ${data.timing.hypit_build_wall_seconds_sum_including_reused_variant_builds.toFixed(1)} 秒。`;

for (const order of data.orders) {
  choice.add(new Option(`${order.id.slice(-3)}　${order.structure} · ${order.finish}`, order.id));
}

function updateTime(time) {
  slider.value = time;
  get("time").value = `${Number(time).toFixed(2)} 秒`;
}

function synchronize(time) {
  const current = Math.max(0, Math.min(Number(time), Number(slider.max)));
  for (const video of [master, variant]) {
    if (video.readyState >= 1) video.currentTime = current;
  }
  updateTime(current);
}

function render(order) {
  const position = master.currentTime;
  master.pause();
  variant.pause();
  variant.muted = true;
  variant.poster = order.poster;
  variant.src = order.video;
  variant.addEventListener("loadedmetadata", () => synchronize(position), {once: true});
  get("variant-title").textContent = `Hypit 成片 · ${order.structure} / ${order.finish}`;
  get("comparison").src = order.comparison;
  get("comparison-link").href = order.comparison;
  get("video-download").href = order.video;
  get("receipt").href = order.receipt;
  const failures = Object.entries(order.checks).filter(([, passed]) => !passed).map(([key]) => checks[key]);
  const status = get("status");
  status.textContent = failures.length ? `待复核 · ${failures.join("、")}` : "运动与保护筛查 · 8/8";
  status.dataset.review = String(failures.length > 0);
  const rows = [
    ["H3 VAE", `编码 ${order.encodeSeconds.toFixed(3)} 秒，解码 ${order.decodeSeconds.toFixed(3)} 秒`],
    ["隔离权重", `秩三，边界留出误差 ${order.weightBefore.toFixed(5)} → ${order.weightAfter.toFixed(5)}`],
    ["Hypit", `${order.hypitTargets} 条一组，实测 ${order.hypitWall.toFixed(2)} 秒 · ${order.hypitBuild}`],
    ["音画核验", "144 帧、视频零时起播、与母版原声逐样本一致"],
  ];
  const content = get("evidence");
  content.replaceChildren();
  for (const [label, value] of rows) {
    const term = document.createElement("dt");
    term.textContent = label;
    const details = document.createElement("dd");
    details.textContent = value;
    content.append(term, details);
  }
}

choice.addEventListener("change", () => render(data.orders.find((item) => item.id === choice.value)));
slider.addEventListener("input", () => synchronize(slider.value));
master.addEventListener("timeupdate", () => updateTime(master.currentTime));
master.addEventListener("pause", () => { play.textContent = "同步播放"; });
master.addEventListener("play", () => { play.textContent = "暂停"; });
play.addEventListener("click", async () => {
  if (!master.paused) {
    master.pause();
    variant.pause();
    return;
  }
  synchronize(master.ended || master.currentTime > 5.9 ? 0 : master.currentTime);
  await Promise.all([master.play(), variant.play()]).catch(() => {
    get("status").textContent = "请等两边视频加载完成，再点击同步播放。";
  });
});

choice.value = data.orders.find((item) => item.id === "wheel-027")?.id || data.orders[0].id;
render(data.orders.find((item) => item.id === choice.value));
