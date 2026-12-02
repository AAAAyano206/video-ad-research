import { createServer } from "node:http";
import { createReadStream, existsSync, readFileSync, readdirSync, renameSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const root = path.dirname(fileURLToPath(import.meta.url));
const specPath = process.argv[2];
const spec = JSON.parse(readFileSync(specPath, "utf8"));
const allowed = ["/render.html", "/scene.mjs", "/studio-look.mjs", "/coast-look.mjs", "/realcar-track.mjs", "/realcar-light.mjs", "/realcar-reflection.mjs", "/delivery-set.mjs", "/node_modules/three/", "/models/", "/environments/"];
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".jpg": "image/jpeg", ".wasm": "application/wasm" };

const server = createServer((request, response) => {
  const url = new URL(request.url, "http://127.0.0.1");
  if (!allowed.some(prefix => prefix.endsWith("/") ? url.pathname.startsWith(prefix) : url.pathname === prefix)) {
    response.writeHead(404); response.end(); return;
  }
  const file = path.resolve(root, "." + url.pathname);
  if (!file.startsWith(root + path.sep) || !existsSync(file) || !statSync(file).isFile()) {
    response.writeHead(404); response.end(); return;
  }
  response.writeHead(200, { "Content-Type": types[path.extname(file)] || "application/octet-stream" });
  createReadStream(file).pipe(response);
});

function chromePath() {
  const defaultApple = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const cache = path.join(os.homedir(), "Library/Caches/ms-playwright");
  const app = "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing";
  const candidates = [
    process.env.H3_CHROMIUM_EXECUTABLE, chromium.executablePath(), defaultApple,
    ...(existsSync(cache) ? readdirSync(cache).filter(dir => /^chromium-\d+$/.test(dir)).sort().reverse().map(dir => path.join(cache, dir, app)) : []),
  ];
  const executable = candidates.find(file => file && existsSync(file));
  if (!executable) throw new Error("请安装 Chrome，或用 H3_CHROMIUM_EXECUTABLE 指向支持视频编码的 Chromium。");
  return executable;
}

let browser;
try {
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  browser = await chromium.launch({
    executablePath: chromePath(),
    headless: true,
    args: ["--use-angle=metal", "--enable-unsafe-swiftshader", "--autoplay-policy=no-user-gesture-required"],
  });
  const worker = await browser.newPage({ viewport: { width: spec.width, height: spec.height } });
  worker.on("pageerror", error => process.stderr.write(error.message + "\n"));
  await worker.goto(`http://127.0.0.1:${server.address().port}/render.html`);
  await worker.waitForFunction(() => !!window.renderVariant, undefined, { timeout: 20000 });
  for (const row of spec.rows) {
    const normalized = { ...row, width: spec.width, height: spec.height, fps: spec.fps, seconds: spec.seconds, camera: spec.camera };
    const encoded = await worker.evaluate(value => window.renderVariant(value), normalized);
    const file = path.resolve(path.dirname(specPath), row.target);
    if (!file.startsWith(path.dirname(path.resolve(specPath)) + path.sep)) throw new Error("Invalid output path");
    writeFileSync(file + ".part", Buffer.from(encoded.data, "base64"));
    renameSync(file + ".part", file);
    process.stdout.write(JSON.stringify({ id: row.id, frames: encoded.frames, wheels: encoded.wheels, dimensions: encoded.dimensions }) + "\n");
  }
} finally {
  if (browser) await browser.close();
  server.close();
}
