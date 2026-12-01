const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");

function findPlaywright() {
  const candidates = [process.env.H3_PLAYWRIGHT_MODULE, "playwright"];
  const runtimes = path.join(os.homedir(), ".cache", "codex-runtimes");
  if (fs.existsSync(runtimes))
    for (const name of fs.readdirSync(runtimes))
      candidates.push(
        path.join(
          runtimes,
          name,
          "dependencies",
          "node",
          "node_modules",
          "playwright",
        ),
      );
  for (const candidate of candidates.filter(Boolean)) {
    try {
      return require(candidate);
    } catch (error) {
      if (error.code !== "MODULE_NOT_FOUND") throw error;
    }
  }
  throw new Error(
    "未找到 Playwright；请安装 playwright 或设置 H3_PLAYWRIGHT_MODULE",
  );
}

const { chromium } = findPlaywright();

function findChromiumExecutable() {
  if (process.env.H3_CHROMIUM_EXECUTABLE) {
    if (!fs.existsSync(process.env.H3_CHROMIUM_EXECUTABLE))
      throw new Error("H3_CHROMIUM_EXECUTABLE 指向不存在的文件");
    return process.env.H3_CHROMIUM_EXECUTABLE;
  }
  const bundled = chromium.executablePath();
  if (fs.existsSync(bundled)) return bundled;
  const roots = [
    process.env.PLAYWRIGHT_BROWSERS_PATH,
    path.join(os.homedir(), "Library", "Caches", "ms-playwright"),
    path.join(os.homedir(), ".cache", "ms-playwright"),
  ].filter(Boolean);
  const matches = [];
  function visit(directory, depth = 0) {
    if (depth > 7 || !fs.existsSync(directory)) return;
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      const file = path.join(directory, entry.name);
      if (entry.isDirectory()) visit(file, depth + 1);
      else if (
        [
          "Google Chrome for Testing",
          "chrome",
          "chrome-headless-shell",
          "headless_shell",
        ].includes(entry.name)
      )
        matches.push(file);
    }
  }
  roots.forEach((root) => visit(root));
  return matches.sort((left, right) => right.localeCompare(left))[0] || null;
}

const ROOT = path.resolve(__dirname, "..");
const MEDIA = path.resolve(
  ROOT,
  "..",
  "lienyu-h3-ad-workbench",
  "hypit-component-pilot",
  "segment-isolation",
  "results",
  "exports",
  "red-blue.mp4",
);
let reads = 0;
let posts = [];
let rejectFirstPost = true;
let latestJob = null;

const jobBase = {
  id: "browser-smoke-job",
  status: "running",
  stage: "starting",
  message: "正在启动 ModelArts 任务",
  options: { scene: "closing", strength: 3.25 },
  created_at: new Date().toISOString(),
  started_at: new Date().toISOString(),
  media: {},
  events: [
    {
      at: new Date().toISOString(),
      stage: "starting",
      message: "已建立真实任务",
      prompt_id: "h3-prompt-smoke-001",
    },
  ],
};

function job() {
  reads += 1;
  if (reads === 1) latestJob = jobBase;
  else if (reads === 2)
    latestJob = {
      ...jobBase,
      stage: "render",
      message: "镜头已回传，Hypit 正在组片",
      media: { shot_url: "/media/demo.mp4" },
      events: [
        ...jobBase.events,
        {
          at: new Date().toISOString(),
          stage: "render",
          message: "H3 镜头已回传",
        },
      ],
    };
  else
    latestJob = {
      ...jobBase,
      status: "succeeded",
      stage: "verified",
      message: "成片已核验",
      finished_at: new Date().toISOString(),
      media: {
        shot_url: "/media/demo.mp4",
        video_url: "/media/demo.mp4",
        receipt_url: "/api/jobs/browser-smoke-job/receipt",
      },
      events: [
        ...jobBase.events,
        {
          at: new Date().toISOString(),
          stage: "verified",
          message: "成片已核验",
        },
      ],
    };
  return latestJob;
}

function json(response, body) {
  response.writeHead(200, { "content-type": "application/json" });
  response.end(JSON.stringify(body));
}

const server = http.createServer((request, response) => {
  if (request.url === "/")
    return serve(response, path.join(ROOT, "web", "index.html"), "text/html");
  if (request.url === "/static/styles.css")
    return serve(response, path.join(ROOT, "web", "styles.css"), "text/css");
  if (request.url === "/static/app.js")
    return serve(response, path.join(ROOT, "web", "app.js"), "text/javascript");
  if (request.url === "/media/demo.mp4")
    return serveVideo(request, response, MEDIA);
  if (request.url === "/api/health")
    return json(response, {
      modelarts: { ok: true, detail: "mock connected" },
      hypit: { ok: true, detail: "mock connected" },
    });
  if (request.url === "/api/config")
    return json(response, {
      baseline_url: "/media/demo.mp4",
      shots: [
        { id: "closing", label: "收尾车辆" },
        { id: "opening", label: "开场车辆" },
      ],
      default_strength: 3.25,
      strengths: [2.5, 3.25, 4],
      min_strength: 2.5,
      max_strength: 4,
    });
  if (request.url === "/api/jobs" && request.method === "GET")
    return json(response, { jobs: latestJob ? [latestJob] : [] });
  if (request.url === "/api/jobs" && request.method === "POST") {
    let body = "";
    request.on("data", (chunk) => {
      body += chunk;
    });
    request.on("end", () => {
      posts.push(JSON.parse(body));
      if (rejectFirstPost) {
        rejectFirstPost = false;
        response.writeHead(503, { "content-type": "application/json" });
        return response.end(
          JSON.stringify({ detail: "temporary response loss" }),
        );
      }
      latestJob = jobBase;
      return json(response, { job: jobBase });
    });
    return;
  }
  if (request.url === "/api/jobs/browser-smoke-job")
    return json(response, { job: job() });
  if (request.url === "/api/jobs/browser-smoke-job/receipt")
    return json(response, { verified: true });
  response.writeHead(404);
  response.end("not found");
});

function serve(response, file, contentType) {
  response.writeHead(200, {
    "content-type": contentType,
    "accept-ranges": "bytes",
  });
  fs.createReadStream(file).pipe(response);
}

function serveVideo(request, response, file) {
  const size = fs.statSync(file).size;
  const match = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range || "");
  if (!match) {
    response.writeHead(200, {
      "content-type": "video/mp4",
      "content-length": size,
      "accept-ranges": "bytes",
    });
    return fs.createReadStream(file).pipe(response);
  }
  const start = Number(match[1]);
  const end = match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
  response.writeHead(206, {
    "content-type": "video/mp4",
    "content-length": end - start + 1,
    "content-range": `bytes ${start}-${end}/${size}`,
    "accept-ranges": "bytes",
  });
  fs.createReadStream(file, { start, end }).pipe(response);
}

(async () => {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const launchOptions = { headless: true };
  const executablePath = findChromiumExecutable();
  if (executablePath) launchOptions.executablePath = executablePath;
  const browser = await chromium.launch(launchOptions);
  try {
    const page = await browser.newPage({
      viewport: { width: 1366, height: 768 },
    });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(`http://127.0.0.1:${port}/`);
    await page.waitForSelector("#submit-job:not([disabled])");
    assert.match(await page.locator("#modelarts-status").innerText(), /已连接/);
    await page.locator("#submit-job").click();
    await page.waitForFunction(() =>
      document.querySelector("#form-note").textContent.includes("不会另建任务"),
    );
    await page.locator("#submit-job").click();
    await page.waitForSelector("#media-grid.shot-view", { timeout: 8000 });
    assert.equal(
      await page.locator("#result-video").evaluate((video) => video.muted),
      true,
    );
    await page.locator('[data-view="compare"]').click();
    assert.equal(await page.locator("#result-label").innerText(), "生成成片");
    assert.equal(
      await page.locator("#result-state").innerText(),
      "Hypit 组片中",
    );
    assert.equal(
      await page
        .locator("#result-video")
        .evaluate((video) => video.classList.contains("ready")),
      false,
    );
    await page.waitForSelector("#job-status.succeeded", { timeout: 12000 });
    assert.equal(posts.length, 2);
    assert.equal(posts[0].request_id, posts[1].request_id);
    assert.equal(
      await page.locator("#job-id").innerText(),
      "browser-smoke-job",
    );
    assert.equal(
      await page.locator("#model-job-id").innerText(),
      "h3-prompt-smoke-001",
    );
    assert.equal(
      await page
        .locator("#result-video")
        .evaluate((video) => video.classList.contains("ready")),
      true,
    );
    assert.deepEqual(
      await page
        .locator("video")
        .evaluateAll((videos) => videos.map((video) => video.muted)),
      [true, true],
    );
    await page.locator("#mute-button").click();
    assert.deepEqual(
      await page
        .locator("video")
        .evaluateAll((videos) => videos.map((video) => video.muted)),
      [false, true],
    );
    const focusState = await page
      .locator("#result-video")
      .evaluate((video) => ({
        currentTime: video.currentTime,
        duration: video.duration,
        readyState: video.readyState,
        url: video.dataset.url,
        pending: video.dataset.pendingFocus,
      }));
    assert.ok(
      Math.abs(focusState.currentTime - 15) < 0.15,
      `expected 15s focus, received ${JSON.stringify(focusState)}`,
    );
    assert.equal(await page.locator("[data-view=shot]").isDisabled(), false);
    assert.equal(
      await page.locator("#download-receipt").getAttribute("href"),
      "/api/jobs/browser-smoke-job/receipt",
    );
    if (process.env.H3_UI_SCREENSHOT)
      await page.screenshot({
        path: process.env.H3_UI_SCREENSHOT,
        fullPage: true,
      });
    await page.setViewportSize({ width: 390, height: 844 });
    const overflow = await page.evaluate(() => ({
      page: document.documentElement.scrollWidth,
      viewport: innerWidth,
      elements: [...document.querySelectorAll("body *")]
        .filter((node) => node.getBoundingClientRect().right > innerWidth + 1)
        .slice(0, 5)
        .map((node) => [
          node.tagName,
          node.className,
          Math.round(node.getBoundingClientRect().right),
        ]),
    }));
    assert.equal(
      overflow.page <= overflow.viewport,
      true,
      JSON.stringify(overflow),
    );
    assert.deepEqual(errors, []);
    const restored = await browser.newPage({
      viewport: { width: 1100, height: 760 },
    });
    await restored.goto(`http://127.0.0.1:${port}/`);
    await restored.waitForSelector("#job-status.succeeded");
    assert.equal(
      await restored.locator("#job-id").innerText(),
      "browser-smoke-job",
    );
    assert.equal(
      await restored
        .locator('input[name="scene"]:checked')
        .getAttribute("value"),
      "closing",
    );
    assert.equal(
      await restored.locator("#strength-output").textContent(),
      "3.25",
    );
    console.log(
      JSON.stringify({
        passed: true,
        stages_read: reads,
        idempotent_request_retry: true,
        restored_latest_job: true,
        mobile_overflow: false,
      }),
    );
  } finally {
    await browser.close();
    server.close();
  }
})().catch((error) => {
  console.error(error);
  server.close();
  process.exitCode = 1;
});
