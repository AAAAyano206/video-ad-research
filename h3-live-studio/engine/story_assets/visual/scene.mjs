import * as THREE from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { projectRealCar, closeFerrariCabin, streetGlazing, streetShade, addDriveSilhouette } from "./realcar-track.mjs";
import { streetShadow, addStreetContact } from "./realcar-light.mjs";
import { makeStreetReflection } from "./realcar-reflection.mjs";
import { makeDeliverySet } from "./delivery-set.mjs";
import { makeStudio } from "./studio-look.mjs";
import { makeCoast } from "./coast-look.mjs";

const paintColors = {
  blue: 0x173c75, red: 0xb41d29, silver: 0xadb4c0, green: 0x215348, black: 0x24262e, graphite: 0x3a4146,
};
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1.5, 0.15, 480);
const cars = new Map();
const environments = new Map();
let currentCar, currentEnvironment, contact;
let streetReflection;
const hf = new HDRLoader();
const lf = new GLTFLoader();
const draco = new DRACOLoader().setDecoderPath("/node_modules/three/examples/jsm/libs/draco/gltf/");
lf.setDRACOLoader(draco);
const tl = new THREE.TextureLoader();
const realcarShadow = streetShadow();
const lighting = new THREE.HemisphereLight(0xe8efff, 0x625752, .52);
scene.add(lighting);

const key = new THREE.DirectionalLight(0xfff5e9, 1.8);
key.castShadow = true;
key.shadow.mapSize.set(1536, 1536);
key.shadow.camera.left = key.shadow.camera.bottom = -5.3;
key.shadow.camera.right = key.shadow.camera.top = 5.3;
key.shadow.camera.near = .3;
key.shadow.camera.far = 20;
key.shadow.normalBias = .018;
key.shadow.bias = -.00012;
key.shadow.radius = 2.8;
scene.add(key, key.target);

const bounce = new THREE.DirectionalLight(0xe3ecff, .42);
bounce.position.set(-3, 3, -5);
scene.add(bounce);

async function loadCar(id, refinement) {
  const cacheKey = refinement ? id + ":" + refinement : id;
  if (cars.has(cacheKey)) return cars.get(cacheKey);
  const loaded = await lf.loadAsync(`/models/${id}.glb`);
  const car = loaded.scene;
  const matching = id === "ferrari-458";
  const delivery = refinement === "delivery";
  const finished = refinement === "final";
  if (matching) car.rotation.y = Math.PI;
  const sourceBounds = new THREE.Box3().setFromObject(car);
  const dimensions = sourceBounds.getSize(new THREE.Vector3());
  if (dimensions.z < 2 || dimensions.z > 8 || dimensions.y > 4) {
    throw new Error(`Unexpected exterior geometry dimensions for ${id}: ${dimensions.toArray()}`);
  }
  const center = sourceBounds.getCenter(new THREE.Vector3());
  car.position.set(-center.x, -sourceBounds.min.y + .003, -center.z);
  car.updateMatrixWorld(true);
  const footprints = [];
  const painted = new Set();
  const wheels = [];
  const rig = new THREE.Group();
  rig.add(car);
  car.traverse(node => {
    if (/^wheel_(?:fl|fr|rl|rr)$/i.test(node.name)) {
      const bounds = new THREE.Box3().setFromObject(node);
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      wheels.push({ node, rest: node.quaternion.clone(), center, radius: Math.max(.2, size.y / 2) });
      footprints.push({ x: center.x, z: center.z, width: Math.max(.16, size.x) * 1.26, length: Math.max(.39, size.z * .76) });
    }
    if (!node.isMesh) return;
    if (matching && node.material?.name === "Body_Color") {
      node.material = new THREE.MeshPhysicalMaterial({
        name: "Paint_458", color: 0x3a4146, roughness: .27, metalness: .58,
        clearcoat: 1, clearcoatRoughness: .07,
      });
    }
    if (matching && /^metal_(?:chrome|gray)$/.test(node.material?.name || "")) {
      node.material.metalness = .54;
      node.material.roughness = .27;
      node.material.color.setHex(node.material.name === "metal_chrome" ? 0xbcc4ce : 0x747b81);
    }
    if (finished && node.material?.name === "Interior_light") {
      // The stock open car uses a bright material for both the cabin and
      // exposed wheel wells. Dark lining matches the covered car.
      node.material.color.setHex(0x303637);
      node.material.metalness = 0;
      node.material.roughness = .84;
    }
    if (matching && node.material?.name === "Glass_Gray") {
      node.material = finished ? streetGlazing(.34) : new THREE.MeshPhysicalMaterial({
        name: "Glass_458", color: 0x4e6979, metalness: .08, roughness: .105,
        transparent: true, opacity: .50, side: THREE.DoubleSide, depthWrite: false,
      });
    }
    if (delivery && /^glass/i.test(node.material?.name || "")) {
      const glass = streetGlazing(.43);
      glass.name = node.material.name;
      node.material = glass;
    }
    const surfaces = Array.isArray(node.material) ? node.material : [node.material];
    node.castShadow = surfaces.some(surface => !surface.transparent && !/^Glass/i.test(surface.name));
    node.receiveShadow = true;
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
  if (matching) closeFerrariCabin(rig, painted.values().next().value, finished);
  if (delivery) {
    const wheel = car.getObjectByName("Steering_Wheel");
    if (wheel) addDriveSilhouette(rig, rig.worldToLocal(wheel.getWorldPosition(new THREE.Vector3())));
  }
  if (refinement) {
    const materials = new Set();
    rig.traverse(node => {
      if (node.isMesh) for (const material of [node.material].flat()) materials.add(material);
    });
    for (const material of materials) {
      if (material.isMeshStandardMaterial) realcarShadow.attach(material);
    }
  }
  const item = { rig, dimensions, painted, footprints, wheels, delivery };
  cars.set(cacheKey, item);
  return item;
}

async function loadEnvironment(id, aligned, delivery) {
  const cacheKey = delivery ? id + ":delivery" : aligned ? id + ":aligned" : id;
  if (environments.has(cacheKey)) return environments.get(cacheKey);
  const cfg = await fetch(`/environments/${id}.json`).then(response => {
    if (!response.ok) throw new Error("Missing photographic environment configuration");
    return response.json();
  });
  const [hdr, panorama, concrete, normal] = await Promise.all([
    hf.loadAsync(`/environments/${id === "studio" ? "studio-light" : id}.hdr`),
    tl.loadAsync(`/environments/${id}.jpg`),
    tl.loadAsync(`/environments/${id === "street" ? "coast" : id}-ground.jpg`),
    tl.loadAsync(`/environments/${id === "street" ? "coast" : id}-normal.jpg`),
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
    color: aligned ? 0xf0e0ca : id === "studio" ? 0xbfc5cd : 0xbab3ad, map: concrete, normalMap: normal,
    roughness: id === "studio" ? .48 : .9, metalness: 0,
    clearcoat: id === "studio" ? .32 : 0, normalScale: new THREE.Vector2(.25, .25),
  });
  const floorWidth = id === "street" ? 180 : delivery ? 110 : 24;
  const floorGeometry = id === "studio" ? new THREE.CircleGeometry(95, 96) : new THREE.PlaneGeometry(floorWidth, 130);
  const floor = new THREE.Mesh(floorGeometry, floorMaterial);
  floor.rotation.x = -Math.PI / 2;
  stage.add(floor);
  if (aligned && id === "street") realcarShadow.attach(floorMaterial);
  else if (id === "street") stage.add(streetShade());
  floor.receiveShadow = true;
  const studioLook = id === "studio" ? makeStudio({ stage, floor, renderer }) : null;
  const coastLook = id === "coast" ? makeCoast({ stage, floor }) : null;
  if (delivery) makeDeliverySet({ id, stage });
  const item = { stage, panorama, specular, cfg, studioLook, coastLook };
  environments.set(cacheKey, item);
  return item;
}

function shadowFootprints(footprints) {
  const group = new THREE.Group();
  const sprite = document.createElement("canvas");
  sprite.width = sprite.height = 64;
  const context = sprite.getContext("2d");
  const fade = context.createRadialGradient(32, 32, 5, 32, 32, 32);
  fade.addColorStop(0, "rgba(14,16,19,0.78)");
  fade.addColorStop(.36, "rgba(14,16,19,0.59)");
  fade.addColorStop(1, "rgba(14,16,19,0)");
  context.fillStyle = fade;
  context.fillRect(0, 0, 64, 64);
  const texture = new THREE.CanvasTexture(sprite);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.MeshBasicMaterial({
    map: texture, transparent: true, depthWrite: false, toneMapped: false,
  });
  for (const footprint of footprints) {
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(footprint.width, footprint.length), material);
    plane.rotation.x = -Math.PI / 2;
    plane.position.set(footprint.x, .006, footprint.z);
    group.add(plane);
  }
  return { group, texture, material };
}

async function select(job) {
  renderer.setSize(job.width, job.height, false);
  camera.aspect = job.width / job.height;
  camera.updateProjectionMatrix();
  const delivery = job.motion === "delivery";
  const refinement = delivery ? "delivery" :
    job.vehicle_id === "ferrari-458" && job.environment_id === "street" ? job.refinement : undefined;
  const [car, env] = await Promise.all([
    loadCar(job.vehicle_id, refinement), loadEnvironment(job.environment_id, !!refinement, delivery),
  ]);
  if (currentCar) scene.remove(currentCar.rig);
  key.target.position.set(0, 0, 0);
  camera.clearViewOffset();
  if (currentEnvironment) scene.remove(currentEnvironment.stage);
  if (contact) {
    scene.remove(contact.group);
    for (const plane of contact.group.children) plane.geometry.dispose();
    contact.texture.dispose();
    contact.material.dispose();
    contact.underbody?.texture.dispose();
    contact.underbody?.material.dispose();
  }
  const studio = env.studioLook;
  const photo = studio && job.reflectionTrial !== "virtual";
  const polished = photo && job.reflectionTrial !== "photo";
  for (const material of car.painted) {
    material.color.set(paintColors[job.paint_id]);
    material.metalness = delivery ? .65 : refinement === "final" ? .70 : job.vehicle_id === "ferrari-458" ? .54 : .37;
    material.roughness = delivery ? .23 : refinement === "final" ? .21 : .26;
    material.envMapIntensity = 1.23;
    if (material.isMeshPhysicalMaterial) {
      material.clearcoat = .96;
      material.clearcoatRoughness = delivery ? .105 : refinement === "final" ? .09 : job.vehicle_id === "ferrari-458" ? .075 :
        (polished ? (job.photoRoughness ?? env.cfg.photoRoughness) : .18);
    }
  }
  currentCar = car;
  currentEnvironment = env;
  contact = shadowFootprints(car.footprints);
  if (refinement) contact.underbody = addStreetContact(contact.group);
  car.rig.position.set(0, 0, 0);
  car.rig.rotation.y = 0;
  scene.add(car.rig, env.stage, contact.group);
  scene.environment = photo || !studio ? env.specular.texture : studio.environment.texture;
  scene.environmentIntensity = photo ? (job.photoGain ?? env.cfg.photoGain) : env.cfg.reflectance || 1;
  const negative = job.camera[0].azimuth < 0;
  const yy = negative ? (env.cfg.rotation || 0) : (env.cfg.rightRotation ?? env.cfg.rotation ?? 0);
  const rotation = THREE.MathUtils.degToRad(yy);
  if (delivery) env.coastLook?.setDrive();
  else env.coastLook?.setSide(negative);
  scene.environmentRotation.y = photo
    ? THREE.MathUtils.degToRad((job.photoAngle ?? env.cfg.photoAngle) * (negative ? 1 : -1))
    : (studio ? 0 : rotation);
  if (refinement === "final" || (delivery && job.environment_id === "street")) {
    streetReflection ??= makeStreetReflection(renderer);
    scene.environment = streetReflection.texture;
    scene.environmentRotation.y = 0;
  }
  if (delivery && env.coastLook) {
    env.driveSun = new THREE.Vector3().fromArray(env.cfg.sunDirection)
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), rotation);
  }
  scene.backgroundRotation.y = rotation;
  scene.background = studio?.background || env.panorama;
  scene.fog = studio?.fog || null;
  renderer.toneMappingExposure = studio ? 1.03 : env.cfg.exposure || 1;
  const side = negative ? 1 : -1;
  key.color.setHex(studio ? 0xf2f5ff : 0xffeedb);
  key.position.set(studio ? 3.8 * side : 3.0 * side, studio ? 7.1 : 5.9, -3.9);
  key.intensity = studio ? 1.8 : 2.30;
  bounce.position.set(-4.3 * side, 3.9, 2.2);
  bounce.intensity = studio ? .63 : .34;
  if (!studio && job.reflectionTrial !== "virtual") {
    // Rotate the light direction by the same amount as the photographed horizon.
    key.position.fromArray(env.cfg.sunDirection)
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), rotation).multiplyScalar(9);
    bounce.position.set(4.3 * side, 3.9, -2.2);
    bounce.intensity = .72;
  }
  lighting.intensity = studio ? .44 : .55;
  renderer.shadowMap.needsUpdate = true;
}

// Keep every storyboard anchor while smoothing the speed between adjoining anchors.
function interpolate(keys, index, fraction, field, fallback) {
  const value = key => key[field] ?? fallback;
  const before = keys[index - 1], after = keys[index];
  const span = after.time - before.time;
  const rate = (left, right) => (value(right) - value(left)) / (right.time - left.time);
  const between = rate(before, after);
  const slope = (left, right) => left * right > 0 ? (2 * left * right) / (left + right) : 0;
  const start = index > 1 ? slope(rate(keys[index - 2], before), between) * span : 0;
  const end = index < keys.length - 1 ? slope(between, rate(after, keys[index + 1])) * span : 0;
  const f2 = fraction * fraction, f3 = f2 * fraction;
  return (2 * f3 - 3 * f2 + 1) * value(before) + (f3 - 2 * f2 + fraction) * start
    + (-2 * f3 + 3 * f2) * value(after) + (f3 - f2) * end;
}

function pose(time, keys) {
  const index = keys.findIndex(key => key.time >= time);
  if (index <= 0) return index === 0 ? keys[0] : keys.at(-1);
  const a = keys[index - 1], b = keys[index];
  const fraction = (time - a.time) / (b.time - a.time);
  return {
    azimuth: interpolate(keys, index, fraction, "azimuth", 0),
    distanceScale: interpolate(keys, index, fraction, "distanceScale", 1),
  };
}

function draw(seconds, job) {
  if (job.vehicle_id === "ferrari-458" || currentCar.delivery) {
    projectRealCar({ seconds, keys: job.camera, car: currentCar, contact, camera, scene, key, bounce,
      shadow: contact.underbody ? realcarShadow : undefined,
      coastSun: currentCar.delivery ? currentEnvironment.driveSun : undefined });
    renderer.shadowMap.needsUpdate = true;
    renderer.render(scene, camera);
    return;
  }
  const point = pose(seconds, job.camera);
  const azimuth = THREE.MathUtils.degToRad(point.azimuth);
  const radius = 6.8 * (point.distanceScale || 1) * Math.max(1, currentCar.dimensions.z / 4.60);
  const travel = Math.min(1, seconds / job.seconds);
  const height = 1.35 - .14 * Math.sin(Math.PI * travel / 2);
  camera.position.set(-radius * Math.sin(azimuth), height, -radius * Math.cos(azimuth));
  camera.lookAt(0, .69 + .13 * (currentCar.dimensions.y - 1.25), 0);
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
  if (job.still !== undefined) {
    const data = renderer.domElement.toDataURL("image/png").split(",")[1];
    if (!job.measureWheels) return { data };
    const project = point => {
      const ndc = currentCar.rig.localToWorld(point).project(camera);
      return [(ndc.x + 1) * job.width / 2, (1 - ndc.y) * job.height / 2];
    };
    const wheels = Object.fromEntries(currentCar.wheels.map(({ node, center }) => [node.name, {
      center: project(center.clone()), patch: project(center.clone().setY(0)), local: center.toArray(),
    }]));
    return { data, wheels, dimensions: currentCar.dimensions.toArray() };
  }
  let fault;
  const chunks = [];
  const config = {
    codec: currentCar.delivery ? "avc1.42001f" : "avc1.420020", width: job.width, height: job.height, framerate: job.fps,
    bitrate: currentCar.delivery ? 2100000 : 825000, latencyMode: "realtime",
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
