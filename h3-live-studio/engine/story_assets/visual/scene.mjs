import * as THREE from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const paintColors = {
  blue: 0x173c75, red: 0xb41d29, silver: 0xadb4c0, green: 0x215348, black: 0x24262e,
};
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1.5, 0.15, 480);
const cars = new Map();
const environments = new Map();
let currentCar, currentEnvironment, contact;
const hf = new HDRLoader();
const lf = new GLTFLoader();
const tl = new THREE.TextureLoader();
const lighting = new THREE.HemisphereLight(0xe8efff, 0x625752, .52);
scene.add(lighting);

// Add a broad local fill so charcoal rims and low-key paints stay readable.
const fill = new THREE.DirectionalLight(0xfff2e4, 1.55);
fill.position.set(4, 7, 1);
scene.add(fill);

async function loadCar(id) {
  if (cars.has(id)) return cars.get(id);
  const loaded = await lf.loadAsync(`/models/${id}.glb`);
  const car = loaded.scene;
  const sourceBounds = new THREE.Box3().setFromObject(car);
  const dimensions = sourceBounds.getSize(new THREE.Vector3());
  if (dimensions.z < 2 || dimensions.z > 8 || dimensions.y > 4) {
    throw new Error(`Unexpected exterior geometry dimensions for ${id}: ${dimensions.toArray()}`);
  }
  const center = sourceBounds.getCenter(new THREE.Vector3());
  car.position.set(-center.x, -sourceBounds.min.y + .018, -center.z);
  const painted = new Set();
  car.traverse(node => {
    if (!node.isMesh) return;
    const surfaces = Array.isArray(node.material) ? node.material : [node.material];
    for (const surface of surfaces) {
      if (/^Paint_(?!Ivory)/i.test(surface.name)) painted.add(surface);
      if (/^Plate/i.test(surface.name)) {
        surface.map = null;
        surface.color.setHex(0x333940);
      }
      if (/^glass/i.test(surface.name)) {
        surface.envMapIntensity = 1.25;
        surface.roughness = Math.min(surface.roughness, .2);
      }
    }
  });
  if (!painted.size) throw new Error(`Missing named paint material for ${id}`);
  const item = { car, dimensions, painted };
  cars.set(id, item);
  return item;
}

async function loadEnvironment(id) {
  if (environments.has(id)) return environments.get(id);
  const cfg = await fetch(`/environments/${id}.json`).then(response => {
    if (!response.ok) throw new Error("Missing photographic environment configuration");
    return response.json();
  });
  const [hdr, panorama, concrete, normal] = await Promise.all([
    hf.loadAsync(`/environments/${id}.hdr`),
    tl.loadAsync(`/environments/${id}.jpg`),
    tl.loadAsync(`/environments/${id}-ground.jpg`),
    tl.loadAsync(`/environments/${id}-normal.jpg`),
  ]);
  hdr.mapping = THREE.EquirectangularReflectionMapping;
  const prefilter = new THREE.PMREMGenerator(renderer);
  const specular = prefilter.fromEquirectangular(hdr);
  hdr.dispose();
  prefilter.dispose();
  panorama.colorSpace = THREE.SRGBColorSpace;
  panorama.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
  const stage = new THREE.Group();
  panorama.mapping = THREE.EquirectangularReflectionMapping;
  for (const texture of [concrete, normal]) {
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(id === "studio" ? 16 : 11, id === "studio" ? 16 : 11);
    texture.anisotropy = 8;
  }
  concrete.colorSpace = THREE.SRGBColorSpace;
  const floorMaterial = new THREE.MeshPhysicalMaterial({
    color: id === "studio" ? 0xbfc5cd : 0xbab3ad, map: concrete, normalMap: normal,
    roughness: id === "studio" ? .48 : .9, metalness: 0,
    clearcoat: id === "studio" ? .32 : 0, normalScale: new THREE.Vector2(.25, .25),
  });
  const floorGeometry = id === "studio" ? new THREE.CircleGeometry(95, 96) : new THREE.PlaneGeometry(24, 130);
  const floor = new THREE.Mesh(floorGeometry, floorMaterial);
  floor.rotation.x = -Math.PI / 2;
  stage.add(floor);
  const curb = new THREE.Group();
  if (id === "coast") {
    const barrier = new THREE.MeshStandardMaterial({ color: 0x929295, roughness: .94 });
    const cap = new THREE.MeshStandardMaterial({ color: 0xcac5ba, roughness: .89 });
    const base = new THREE.Mesh(new THREE.BoxGeometry(.34, .38, 130), barrier);
    base.position.y = .16;
    const top = new THREE.Mesh(new THREE.BoxGeometry(.42, .065, 130), cap);
    top.position.y = .37;
    curb.add(base, top);
    stage.add(curb);
  }
  const item = { stage, curb, floor, panorama, specular, cfg };
  environments.set(id, item);
  return item;
}

function groundContact(dimensions) {
  const map = document.createElement("canvas");
  map.width = 128; map.height = 256;
  const ctx = map.getContext("2d");
  ctx.setTransform(1, 0, 0, 1.9, 0, 0);
  const shadow = ctx.createRadialGradient(64, 66, 12, 64, 66, 63);
  shadow.addColorStop(0, "rgba(14,18,26,0.83)");
  shadow.addColorStop(.55, "rgba(14,18,26,0.56)");
  shadow.addColorStop(1, "rgba(14,18,26,0)");
  ctx.fillStyle = shadow;
  ctx.fillRect(0, 0, 128, 135);
  const texture = new THREE.CanvasTexture(map);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, toneMapped: false });
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(dimensions.x * 1.52, dimensions.z * 1.24), material);
  plane.rotation.x = -Math.PI / 2;
  plane.position.y = .009;
  return plane;
}

async function select(job) {
  renderer.setSize(job.width, job.height, false);
  camera.aspect = job.width / job.height;
  camera.updateProjectionMatrix();
  const [car, env] = await Promise.all([loadCar(job.vehicle_id), loadEnvironment(job.environment_id)]);
  if (currentCar) scene.remove(currentCar.car);
  if (currentEnvironment) scene.remove(currentEnvironment.stage);
  if (contact) {
    scene.remove(contact);
    contact.material.map.dispose();
    contact.material.dispose();
    contact.geometry.dispose();
  }
  for (const material of car.painted) {
    material.color.set(paintColors[job.paint_id]);
    material.metalness = .45;
    material.roughness = .29;
    material.envMapIntensity = 1.23;
    if (material.isMeshPhysicalMaterial) {
      material.clearcoat = .96;
      material.clearcoatRoughness = .13;
    }
  }
  currentCar = car;
  currentEnvironment = env;
  contact = groundContact(car.dimensions);
  scene.add(car.car, env.stage, contact);
  scene.environment = env.specular.texture;
  scene.environmentIntensity = env.cfg.reflectance || 1;
  const negative = job.camera[0].azimuth < 0;
  const yy = negative ? (env.cfg.rotation || 0) : (env.cfg.rightRotation ?? env.cfg.rotation ?? 0);
  const rotation = THREE.MathUtils.degToRad(yy);
  env.curb.position.x = negative ? -5.65 : 5.65;
  if (job.environment_id === "coast") env.floor.position.x = negative ? 6.37 : -6.37;
  scene.environmentRotation.y = rotation;
  scene.backgroundRotation.y = rotation;
  scene.background = job.environment_id === "studio" ? new THREE.Color(0xc4c6cc) : env.panorama;
  scene.fog = job.environment_id === "studio" ? new THREE.Fog(0xc4c6cc, 6, 25) : null;
  renderer.toneMappingExposure = env.cfg.exposure || 1;
  fill.intensity = env.cfg.fill || 1.55;
  lighting.intensity = env.cfg.ambient || .52;
}

function pose(time, keys) {
  const index = keys.findIndex(key => key.time >= time);
  if (index <= 0) return index === 0 ? keys[0] : keys.at(-1);
  const a = keys[index - 1], b = keys[index];
  const f = (time - a.time) / (b.time - a.time);
  return {
    azimuth: THREE.MathUtils.lerp(a.azimuth, b.azimuth, f),
    distanceScale: THREE.MathUtils.lerp(a.distanceScale || 1, b.distanceScale || 1, f),
  };
}

function draw(seconds, job) {
  const point = pose(seconds, job.camera);
  const azimuth = THREE.MathUtils.degToRad(point.azimuth);
  const radius = 6.8 * (point.distanceScale || 1) * Math.max(1, currentCar.dimensions.z / 4.60);
  camera.position.set(-radius * Math.sin(azimuth), 1.54, -radius * Math.cos(azimuth));
  camera.lookAt(0, .71, 0);
  renderer.render(scene, camera);
}

function base64(buffer) {
  const array = new Uint8Array(buffer);
  let text = "";
  for (let i = 0; i < array.length; i += 0x8000) text += String.fromCharCode(...array.subarray(i, i + 0x8000));
  return btoa(text);
}

window.renderVariant = async function (job) {
  await select(job);
  draw(job.still ?? 0, job);
  if (job.still !== undefined) return { data: renderer.domElement.toDataURL("image/png").split(",")[1] };
  let fault;
  const chunks = [];
  const config = {
    codec: "avc1.420020", width: job.width, height: job.height, framerate: job.fps,
    bitrate: 650000, latencyMode: "realtime",
    hardwareAcceleration: "prefer-hardware", avc: { format: "annexb" },
  };
  if (!(await VideoEncoder.isConfigSupported(config)).supported) config.hardwareAcceleration = "no-preference";
  if (!(await VideoEncoder.isConfigSupported(config)).supported) throw new Error("此 Chromium 无可用 H.264 视频编码器。");
  const encoder = new VideoEncoder({
    output(packet) {
      const bytes = new Uint8Array(packet.byteLength);
      packet.copyTo(bytes);
      chunks.push(bytes);
    },
    error(error) { fault = error; },
  });
  try {
    encoder.configure(config);
    for (let frame = 0; frame < job.fps * job.seconds; frame++) {
      draw(frame / job.fps, job);
      const image = new VideoFrame(renderer.domElement, { timestamp: Math.round(frame * 1e6 / job.fps) });
      encoder.encode(image, { keyFrame: frame % (job.fps * 2) === 0 });
      image.close();
      // Backpressure keeps a batch from queuing all raw video frames in memory.
      if (encoder.encodeQueueSize > 7) await encoder.flush();
      if (fault) throw fault;
    }
    await encoder.flush();
    if (fault) throw fault;
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
  if (chunks.length !== job.fps * job.seconds) throw new Error(`Encoded frames mismatch: ${chunks.length}`);
  const size = chunks.reduce((length, packet) => length + packet.length, 0);
  const video = new Uint8Array(size);
  let offset = 0;
  for (const packet of chunks) {
    video.set(packet, offset);
    offset += packet.length;
  }
  return { data: base64(video.buffer), frames: chunks.length };
};
window.rendererInfo = { revision: THREE.REVISION, codec: typeof VideoEncoder !== "undefined", size: renderer.capabilities.maxTextureSize };
