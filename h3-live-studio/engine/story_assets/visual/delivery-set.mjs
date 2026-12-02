import * as THREE from "three";

const laneCenter = [
  [0, -6.6], [-.06, -4], [-.55, -1.8], [-1.7, .8], [-3.5, 2.65],
  [-5.7, 3.72], [-7.9, 4.04], [-10.7, 3.64], [-13.5, 3.07], [-16.5, 2.4],
];

function material(color, options) {
  return new THREE.MeshStandardMaterial({ color, roughness: .86, ...options });
}

function place(parent, geometry, surface, positions, shadows = false) {
  const mesh = new THREE.InstancedMesh(geometry, surface, positions.length);
  const transform = new THREE.Matrix4();
  positions.forEach(([x, y, z], i) => mesh.setMatrixAt(i, transform.makeTranslation(x, y, z)));
  mesh.instanceMatrix.needsUpdate = true;
  mesh.castShadow = shadows;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function box(parent, dimensions, surface, points, shadows = false) {
  return place(parent, new THREE.BoxGeometry(...dimensions), surface, points, shadows);
}

function dashes(parent, curve, paint, start, end, offset, width) {
  const points = [];
  const distance = curve.getLength();
  const constY = .016;
  for (let m = start; m < end; m += .105) {
    const t = Math.min(m, end) / distance;
    const point = curve.getPointAt(t);
    const heading = curve.getTangentAt(t);
    const x = point.x - heading.z * offset;
    const z = point.z + heading.x * offset;
    points.push(x - heading.z * width / 2, constY, z + heading.x * width / 2);
    points.push(x + heading.z * width / 2, constY, z - heading.x * width / 2);
  }
  const indices = [];
  for (let n = 0; n < points.length / 3 - 2; n += 2) {
    indices.push(n, n + 1, n + 2, n + 1, n + 3, n + 2);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, paint);
  mesh.receiveShadow = true;
  parent.add(mesh);
}

function outlines(set, coast) {
  const paint = material(coast ? 0xcccbba : 0xb8baae, {
    side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  });
  const curve = new THREE.CatmullRomCurve3(laneCenter.map(([x, z]) => new THREE.Vector3(x, 0, z)));
  const distance = curve.getLength();
  for (let m = .35; m < distance - .4; m += coast ? 3.16 : 3.64) {
    dashes(set, curve, paint, m, Math.min(distance, m + (coast ? .58 : .73)), -2.72, .071);
  }
}

function facade(set) {
  const wall = material(0xa9a69e);
  const wallPiers = material(0xb9b4a9);
  const sill = material(0xb1b1a9, { roughness: .72 });
  const sidewalk = material(0xaaa198);
  const tileA = material(0xb9b1a7);
  const tileB = material(0xb5ada2);
  const curb = material(0xc4bbaf);
  const glazing = new THREE.MeshPhysicalMaterial({
    color: 0x364850, roughness: .26, metalness: .21, clearcoat: .65, clearcoatRoughness: .18,
  });
  const trim = material(0x333b3f, { metalness: .33, roughness: .53 });
  const plinth = material(0x7e7e77);

  const bays = Array.from({ length: 15 }, (_, i) => (i - 8) * 3.9);
  const bars = bays.map(x => [x, 2.5, -10.57]);
  box(set, [59, 5.25, .44], wall, [[-3.5, 2.54, -11.49]], true);
  box(set, [59, .10, 2.58], sidewalk, [[-3.5, .012, -9.79]]);
  box(set, [59, .108, .28], curb, [[-3.5, .034, -8.48]]);
  box(set, [59, .36, .3], plinth, [[-3.5, .18, -11.03]]);
  box(set, [59, .19, .79], sill, [[-3.5, 3.87, -10.97]], true);
  box(set, [.8, 4.76, .89], wallPiers, bars, true);
  box(set, [3.16, .931, .58], wall, bays.map(x => [x + 1.95, .55, -10.94]), true);

  const panes = bays.flatMap(x => [x + 1.21, x + 2.70]);
  box(set, [1.23, 2.25, .09], glazing, panes.map(x => [x, 2.28, -11.20]));
  box(set, [1.40, .074, .23], trim, panes.flatMap(x => [[x, 1.15, -11.17], [x, 3.41, -11.17]]));
  box(set, [.058, 2.34, .22], trim, panes.flatMap(x => [[x - .637, 2.28, -11.17], [x + .637, 2.28, -11.17]]));
  box(set, [1.23, .045, .115], trim, panes.map(x => [x, 2.19, -11.12]));
  box(set, [1.51, .109, .52], sill, panes.map(x => [x, 1.079, -11.12]));

  const slabs = Array.from({ length: 44 }, (_, i) => (i - 24) * 1.32);
  box(set, [1.30, .047, .98], tileA, slabs.map(x => [x, .079, -9.08]));
  box(set, [1.30, .047, .98], tileB, slabs.map(x => [x + .66, .079, -10.10]));
}

function planters(set) {
  const concrete = material(0x777972);
  const soil = material(0x3b3630);
  const palette = [material(0x494f32), material(0x535a3a), material(0x606842)];
  const locations = [[-20.6, -9.36], [-11.0, -9.43], [-1.35, -9.36], [7.2, -9.43]];
  box(set, [1.54, .33, .61], concrete, locations.map(([x, z]) => [x, .23, z]), true);
  box(set, [1.42, .026, .52], soil, locations.map(([x, z]) => [x, .408, z]));
  const geometry = new THREE.IcosahedronGeometry(.20, 1);
  locations.forEach(([x, z], site) => {
    for (let tone = 0; tone < palette.length; tone++) {
      const shrubs = Array.from({ length: 7 }, (_, i) => {
        const angle = i * 2.4 + tone * .66 + site * .5;
        return [
          x - .54 + i * .16 + .11 * Math.cos(angle),
          .48 + (i % 3) * .046 + .032 * Math.sin(angle),
          z + .158 * Math.sin(angle + terrainOffset(tone)),
        ];
      });
      place(set, geometry, palette[tone], shrubs, true);
    }
  });
}

function terrainOffset(tone) {
  return tone * 1.8;
}

/** Real geometry for the moving subject. All details stay in world space as the camera follows the car. */
export function makeDeliverySet({ id, stage }) {
  if (id !== "street" && id !== "coast") return null;
  const set = new THREE.Group();
  set.name = "moving-shot-road";
  outlines(set, id === "coast");
  if (id === "street") {
    facade(set);
    planters(set);
  }
  stage.add(set);
  return set;
}
