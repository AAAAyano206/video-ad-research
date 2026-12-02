import * as THREE from "three";

function rgbaTexture(width, height, pixel) {
  const bytes = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 4;
      bytes.set(pixel(x, y), offset);
    }
  }
  const texture = new THREE.DataTexture(bytes, width, height);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

// Deterministic grain makes consecutive frames and repeated exports use the same surface.
function grain(x, y) {
  const i = Math.imul(x + 1203, 1597334677) ^ Math.imul(y + 461, 3812015801);
  return ((Math.imul(i ^ (i >>> 16), 2246822519) >>> 8) & 255) / 255;
}

function concreteSurface() {
  const texture = rgbaTexture(256, 128, (x, y) => {
    const coarse = (grain(x >> 4, y >> 3) - .5) * 11;
    const fine = (grain(x, y) - .5) * 26;
    const pits = grain(x, y + 207) > .977 ? -36 : 0;
    // Thin bleached lip and darker waterline, with vertical mineral streaks.
    const salt = 3 * Math.cos(x * .54) + 4 * Math.sin(x * .096 + y * .013);
    const runoff = (grain(x >> 2, 40) ** 5) * (128 - y) * .19;
    const waterline = Math.max(0, 27 - y) * .78;
    const value = THREE.MathUtils.clamp(167 + coarse + fine + pits + salt - runoff - waterline, 67, 212);
    return [value + 6, value + 4, value, 255];
  });
  return new THREE.MeshStandardMaterial({ map: texture, color: 0xc7cbd1, roughness: .95 });
}

function paintedMark() {
  const texture = rgbaTexture(128, 128, (x, y) => {
    const edge = Math.min(x, y, 127 - x, 127 - y);
    const speckle = grain(x, y);
    const wear = grain(x >> 3, y >> 3) < .22 && speckle < .74;
    const opacity = wear ? 45 + 88 * speckle : 166 + 68 * speckle;
    return [219, 218, 201, Math.round(opacity * Math.min(1, edge / 3))];
  });
  return new THREE.MeshStandardMaterial({
    map: texture, transparent: true, depthWrite: false, polygonOffset: true,
    polygonOffsetFactor: -2, polygonOffsetUnits: -1, roughness: .91,
  });
}

function copies(geometry, material, zPositions, height, casts = false) {
  const mesh = new THREE.InstancedMesh(geometry, material, zPositions.length);
  const placement = new THREE.Matrix4();
  zPositions.forEach((z, i) => {
    mesh.setMatrixAt(i, placement.makeTranslation(0, height, z));
  });
  mesh.instanceMatrix.needsUpdate = true;
  mesh.castShadow = casts;
  mesh.receiveShadow = true;
  return mesh;
}

function makeQuayEdge() {
  const shore = new THREE.Group();
  const wall = concreteSurface();
  const joint = new THREE.MeshStandardMaterial({ color: 0x434348, roughness: .94 });
  const paint = new THREE.MeshStandardMaterial({ color: 0x262a29, roughness: .74, metalness: .2 });
  const iron = new THREE.MeshStandardMaterial({ color: 0x4c4540, roughness: .81, metalness: .37 });
  const block = new THREE.BoxGeometry(.55, .28, 2.82);
  const coping = new THREE.BoxGeometry(.67, .062, 2.808);
  const seam = new THREE.BoxGeometry(.51, .24, .026);

  const grid = Array.from({ length: 27 }, (_, index) => (index - 13) * 2.85);
  shore.add(
    copies(block, wall, grid, .12),
    copies(coping, wall, grid, .278),
    copies(seam, joint, grid.map(z => z + 1.425), .113),
  );

  const footsteps = [-13.5, -6.6, .6, 7.9, 15.1];
  const footShape = new THREE.CylinderGeometry(.15, .18, .046, 20);
  const postShape = new THREE.CylinderGeometry(.073, .097, .335, 20);
  const headShape = new THREE.CylinderGeometry(.128, .112, .077, 20);
  shore.add(
    copies(footShape, iron, footsteps, .324, true),
    copies(postShape, paint, footsteps, .506, true),
    copies(headShape, paint, footsteps, .687, true),
  );
  return shore;
}

/** Put a restrained bay and a physical quay edge between the car and the sea panorama. */
export function makeCoast({ stage, floor }) {
  const shore = makeQuayEdge();
  const markings = new THREE.Group();
  const mark = paintedMark();
  const shared = new THREE.PlaneGeometry(.087, 1);
  for (const x of [-1.66, 1.66]) {
    for (const z of [-3.21, 3.21]) {
      const stripe = new THREE.Mesh(shared, mark);
      stripe.rotation.x = -Math.PI / 2;
      stripe.position.set(x, .012, z);
      stripe.receiveShadow = true;
      markings.add(stripe);
    }
  }
  stage.add(shore, markings);
  floor.receiveShadow = true;
  return {
    setSide(cameraLeft) {
      const side = cameraLeft ? -1 : 1;
      // The asphalt stops below this lip; the distant photo starts behind it.
      shore.position.x = side * 5.96;
      floor.position.x = -side * 6.12;
    },
    setDrive() {
      shore.rotation.y = Math.PI / 2;
      shore.position.set(0, 0, -8.8);
      floor.position.set(0, 0, 56.22);
      markings.visible = false;
    },
  };
}
