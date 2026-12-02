import * as THREE from "three";

const WIDTH = 1024;
const HEIGHT = 512;
const TAU = Math.PI * 2;
const clamp = (value, low = 0, high = 1) => Math.max(low, Math.min(high, value));
const mix = (a, b, amount) => a + (b - a) * amount;

function smooth(low, high, value) {
  const t = clamp((value - low) / (high - low));
  return t * t * (3 - 2 * t);
}

function hash(x, y) {
  const value = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function noise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const u = smooth(0, 1, x - ix), v = smooth(0, 1, y - iy);
  return mix(mix(hash(ix, iy), hash(ix + 1, iy), u),
    mix(hash(ix, iy + 1), hash(ix + 1, iy + 1), u), v);
}

function sky(x, y, z) {
  const horizon = 1 - smooth(.04, .85, y);
  const cloud = smooth(.44, .81, noise(x * 7 + z * 2, y * 9 + z * 6)) * .39;
  const opening = .2 * smooth(.2, .95, x * .7 - z * .6) * horizon;
  return [
    .42 + .29 * horizon + cloud + opening,
    .77 + .12 * horizon + cloud + opening,
    1.24 - .11 * horizon + .9 * cloud + opening,
  ];
}

function pavement(x, y, z) {
  // The sunlit part of the road is warm, but its reflection should still read gray.
  const warmPatch = smooth(-.63, .78, x * .8 - z * .55);
  const detail = noise(x * 16 + z * 18, 8 * y + 3 * z) * .13;
  const value = .24 + .31 * warmPatch + .09 * smooth(-.72, -.02, y) + detail;
  return [value * 1.09, value * 1.02, value * .89];
}

function stoneFace(z, height, side) {
  const width = side > 0 ? 2.22 : 2.74;
  const u = side * z + (side > 0 ? .29 : 1.13);
  const index = Math.floor(u / width);
  const bay = u / width - index;
  const level = Math.floor(height / 3.25);
  const floorY = height - level * 3.25;
  const panel = hash(index + side * 43, 2 + level);
  const masonry = noise(5 * u, 8 * height) * .055;
  const aged = noise(u * .46, height * .57) * .10;
  const row = height / .53;
  const seam = smooth(.035, .103, Math.abs(row - Math.round(row))) * .035;
  let value = .19 + .15 * panel + aged + masonry + seam;
  value *= .78 + .46 * smooth(.4, 9.4, height);
  const frame = Math.abs(bay - .5);
  const spring = level === 0 ? 1.76 : 2.10;
  const arch = Math.sqrt(Math.max(0, 1 - (frame / .33) ** 2));
  const lip = spring + (level === 0 ? .88 : .39) * arch;
  const sill = level === 0 ? .36 : .54;
  const opening = (1 - smooth(.25, .31, frame))
    * smooth(sill, sill + .12, floorY) * (1 - smooth(lip - .16, lip + .01, floorY));
  const outline = (1 - smooth(.31, .36, frame))
    * smooth(sill - .14, sill - .02, floorY) * (1 - smooth(lip + .04, lip + .20, floorY));
  const window = .055 + .09 * noise(index * 2.1 + 31, floorY + level * 9);
  value = mix(value, .39 + panel * .20, Math.max(0, outline - opening));
  value = mix(value, window, opening);
  const mullion = (1 - smooth(.015, .045, frame)) * opening;
  const bar = (1 - smooth(.025, .08, Math.abs(floorY - 1.49))) * opening;
  value = mix(value, .31 + .22 * panel, Math.max(mullion, bar));
  if (floorY < .10) value *= .72;
  return [value * .93, value * 1.00, value * 1.08];
}

function street(x, y, z) {
  if (y < -.22) return pavement(x, y, z);

  // View from a nominal point between two irregular rows of stone façades.
  // Space down the street remains open, so the skyline is never a global stripe.
  const side = x < 0 ? -1 : 1;
  let light = sky(x, y, z);
  const distance = (side > 0 ? 7.4 : 9.1) / Math.max(.0001, Math.abs(x));
  const along = z * distance;
  const height = 1.25 + y * distance;
  const block = Math.floor((along + 3) / 12);
  const roof = (side > 0 ? 10.3 : 8.8) + 2.4 * hash(block + side * 7, 12)
    + .22 * Math.sin(along * 1.3);
  const facade = (1 - smooth(roof - .31, roof + .36, height))
    * (1 - smooth(22, 32, Math.abs(along)));
  if (facade > 0) {
    const face = stoneFace(along, Math.max(0, height), side);
    light = light.map((value, index) => mix(value, face[index], facade));
  }

  // Broken, muted foliage against the buildings leaves small irregular patches
  // in the clearcoat rather than painting a single graphic stripe on the car.
  const treeA = Math.hypot(x - .83, (y - .39) * 1.38, z - .30);
  const treeB = Math.hypot(x + .74, (y - .26) * 1.42, z + .55) + .041;
  const leaves = noise(x * 34 + z * 47, y * 92) * .62 + noise(x * 61, (y + z) * 47) * .38;
  const foliage = (1 - smooth(.132, .265, Math.min(treeA, treeB) + leaves * .071))
    * smooth(.23, .53, leaves);
  if (foliage > 0) {
    const canopy = [.10 + leaves * .20, .17 + leaves * .24, .10 + leaves * .15];
    light = light.map((value, index) => mix(value, canopy[index], foliage));
  }
  // A nearby facade meets the road below the horizon. Its intersection
  // depends on the viewing angle, instead of lying along a fixed scanline.
  const streetHorizon = -.012 + noise(x * 8, z * 8) * .026;
  const groundEdge = mix(streetHorizon, -1.25 / distance, facade);
  if (y < groundEdge + .047) {
    const amount = smooth(groundEdge - .025, groundEdge + .047, y);
    const road = pavement(x, y, z);
    light = light.map((value, index) => mix(road[index], value, amount));
  }
  return light;
}

/**
 * Approximate only the street's reflected illumination. No footage pixels, car
 * masks, or remote images are used. Use target.texture as scene.environment;
 * keep the visible background and direct sun/shadow under separate control.
 * The +Z axis runs down the street. Start at yaw 0 and intensity .8–1.0.
 * The owning scene can cache target until it is released with target.dispose().
 */
export function makeStreetReflection(renderer) {
  const pixels = new Uint16Array(WIDTH * HEIGHT * 4);
  const half = THREE.DataUtils.toHalfFloat;
  const opaque = half(1);
  for (let row = 0; row < HEIGHT; row++) {
    const elevation = ((row + .5) / HEIGHT - .5) * Math.PI;
    const latitude = Math.cos(elevation);
    const y = Math.sin(elevation);
    for (let column = 0; column < WIDTH; column++) {
      const azimuth = ((column + .5) / WIDTH - .5) * TAU;
      const light = street(latitude * Math.cos(azimuth), y, latitude * Math.sin(azimuth));
      const offset = (row * WIDTH + column) * 4;
      for (let channel = 0; channel < 3; channel++) pixels[offset + channel] = half(light[channel]);
      pixels[offset + 3] = opaque;
    }
  }
  const texture = new THREE.DataTexture(pixels, WIDTH, HEIGHT, THREE.RGBAFormat, THREE.HalfFloatType);
  texture.name = "Synthetic gray-stone street illumination";
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.LinearSRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.wrapS = THREE.RepeatWrapping;
  texture.needsUpdate = true;

  const pmrem = new THREE.PMREMGenerator(renderer);
  try {
    return pmrem.fromEquirectangular(texture);
  } finally {
    texture.dispose();
    pmrem.dispose();
  }
}
