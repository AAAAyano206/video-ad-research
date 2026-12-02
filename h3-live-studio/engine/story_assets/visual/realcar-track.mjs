import * as THREE from "three";

// The study's subject moves. These keys approximate the visible screen geometry
// of the reference, and use the same time clock as its silent 15-second segment.
export function projectRealCar({ seconds, keys, car, contact, camera, scene, key, bounce, shadow, coastSun }) {
  const index = keys.findIndex(point => point.time >= seconds);
  const hi = keys[index < 0 ? keys.length - 1 : index];
  const lo = keys[Math.max(0, (index < 0 ? keys.length - 1 : index) - 1)];
  const fraction = hi.time === lo.time ? 0 : (seconds - lo.time) / (hi.time - lo.time);
  const val = name => THREE.MathUtils.lerp(lo[name], hi[name], fraction);
  const azimuth = THREE.MathUtils.degToRad(val("azimuth"));
  const heading = THREE.MathUtils.degToRad(val("heading"));
  const dims = car.dimensions;
  const apparentWidth = dims.x * Math.abs(Math.cos(azimuth)) + dims.z * Math.abs(Math.sin(azimuth));
  const frameRadius = apparentWidth / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * .5)) * camera.aspect * val("size"));
  const x = val("worldX"), z = val("worldZ");
  car.rig.position.set(x, 0, z);
  car.rig.rotation.y = heading;
  contact.group.position.set(x, 0, z);
  contact.group.rotation.y = heading;

  for (const { node, rest, radius } of car.wheels) {
    node.quaternion.copy(rest);
    node.rotateX(-val("travel") / (car.delivery ? radius : .35));
  }
  camera.clearViewOffset();
  camera.position.set(x - frameRadius * Math.sin(azimuth + heading), val("height"),
    z - frameRadius * Math.cos(azimuth + heading));
  camera.lookAt(x, dims.y * .5, z);
  // Move the center of projection to the hand-marked car position.
  const viewHeight = Math.round(1000 / camera.aspect);
  const offsetX = (.5 - val("centerX")) * 1000;
  const offsetY = (.5 - val("centerY")) * viewHeight;
  camera.setViewOffset(1000, viewHeight, shadow ? offsetX : Math.round(offsetX),
    shadow ? offsetY : Math.round((.5 - val("centerY")) * 1000 / camera.aspect), 1000, viewHeight);

  if (shadow) {
    if (coastSun) {
      key.position.copy(car.rig.position).addScaledVector(coastSun, 12);
      key.target.position.copy(car.rig.position);
      key.intensity = 2.9;
      bounce.intensity = .58;
      scene.environmentIntensity = 1.08;
      shadow.clear();
      return;
    }
    const direction = new THREE.Vector3(-.78, .83, -.51);
    key.position.copy(car.rig.position).addScaledVector(direction, 13);
    key.target.position.copy(car.rig.position);
    key.intensity = 6.8;
    bounce.intensity = .38;
    scene.environmentIntensity = .77;
    shadow.align(camera, val("shadeLeft"), val("shadeRight"), direction);
    return;
  }

  const sun = val("sun");
  key.position.copy(car.rig.position).add(new THREE.Vector3(4.0, 10, -5.0));
  key.target.position.copy(car.rig.position);
  key.intensity = 2.06;
  bounce.intensity = .36 - .11 * sun;
  scene.environmentIntensity = .57 + .28 * sun;
}

function surface(vertices, triangles, material) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices.flat(), 3));
  geometry.setIndex(triangles);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  return mesh;
}

function roofSkin(sections, material) {
  const vertices = [];
  const triangles = [];
  const stride = 11;
  for (const [z, crown, shoulder, halfWidth] of sections) {
    for (let i = 0; i < stride; i++) {
      const u = i / (stride - 1) * 2 - 1;
      vertices.push([u * halfWidth, crown - (crown - shoulder) * u * u, z]);
    }
  }
  for (let row = 0; row < sections.length - 1; row++) {
    for (let col = 0; col < stride - 1; col++) {
      const n = row * stride + col;
      triangles.push(n,n+1,n+stride,n+1,n+stride+1,n+stride);
    }
  }
  const mesh = surface(vertices, triangles, material);
  mesh.castShadow = !material.transparent;
  return mesh;
}

export function streetGlazing(opacity) {
  const material = new THREE.MeshPhysicalMaterial({
    name: "Glass_458", color: 0x344852, roughness: .14, metalness: 0,
    ior: 1.49, clearcoat: .6, clearcoatRoughness: .085,
    side: THREE.DoubleSide, transparent: true, opacity, depthWrite: false, forceSinglePass: true,
  });
  material.userData.streetGlazing = true;
  return material;
}

export function addDriveSilhouette(rig, steering) {
  const cloth = new THREE.MeshStandardMaterial({ color: 0x3b454a, roughness: .94 });
  const skin = new THREE.MeshStandardMaterial({ color: 0x705b4d, roughness: .86 });
  const hair = new THREE.MeshStandardMaterial({ color: 0x211d1d, roughness: .92 });
  const sphere = new THREE.SphereGeometry(1, 18, 12);
  function part(material, dx, dy, dz, scale, incline = 0) {
    const mesh = new THREE.Mesh(sphere, material);
    mesh.position.copy(steering).add(new THREE.Vector3(dx, dy, dz));
    mesh.scale.fromArray(scale);
    mesh.rotation.x = incline;
    mesh.receiveShadow = true;
    rig.add(mesh);
  }
  part(cloth, 0, .045, -.43, [.17, .215, .123], -.14);
  part(skin, 0, .268, -.398, [.054, .107, .059]);
  part(skin, 0, .335, -.386, [.081, .105, .087], .06);
  part(skin, 0, .318, -.311, [.039, .024, .027]);
  part(hair, 0, .376, -.418, [.083, .069, .071], -.17);
  for (const x of [-.122, .122]) {
    part(cloth, x, .055, -.26, [.044,.054,.19], -.1);
    part(cloth, x, .045, -.106, [.039,.040,.13], .06);
    part(skin, x, .038, -.014, [.037,.035,.045]);
  }
}

function cabinDetail(rig) {
  const leather = new THREE.MeshStandardMaterial({ color: 0x333535, roughness: .78 });
  const cloth = new THREE.MeshStandardMaterial({ color: 0x697673, roughness: .92 });
  const skin = new THREE.MeshStandardMaterial({ color: 0x695b51, roughness: .81 });
  const hair = new THREE.MeshStandardMaterial({ color: 0x272523, roughness: .93 });
  const sphere = new THREE.SphereGeometry(1, 16, 12);
  function form(material, position, scale, tilt = 0) {
    const mesh = new THREE.Mesh(sphere, material);
    mesh.position.fromArray(position);
    mesh.scale.fromArray(scale);
    mesh.rotation.x = tilt;
    mesh.receiveShadow = true;
    rig.add(mesh);
  }
  for (const x of [-.35, .35]) {
    form(leather, [x,.68,-.22], [.20,.27,.095], .14);
    form(leather, [x,.91,-.25], [.118,.15,.10], .14);
  }
  form(cloth, [.34,.77,-.09], [.19,.27,.13], -.16);
  form(skin, [.335,1.01,.005], [.085,.117,.086], .1);
  form(hair, [.334,1.064,-.025], [.087,.084,.084], .1);
  form(skin, [.335,.992,.078], [.047,.033,.028]);
  for (const [x, z] of [[.35,.36],[.205,.38]]) {
    form(cloth, [x,.755,.12], [.045,.072,.22], -.13);
    form(cloth, [x,.79,z], [.045,.045,.17], -.26);
    form(skin, [x,.825,z+.145], [.042,.034,.046]);
  }
}

export function closeFerrariCabin(rig, paint, refined = false) {
  // The public 458 mesh ships open. This study fits an approximate hardtop and
  // glass to the observed coupe silhouette so the glass column can be inspected.
  paint.side = refined ? THREE.FrontSide : THREE.DoubleSide;
  const glass = refined ? streetGlazing(.46) : new THREE.MeshPhysicalMaterial({
    color: 0x3c5360, roughness: .09, metalness: .08, clearcoat: .8,
    side: THREE.DoubleSide, transparent: true, opacity: .67, depthWrite: false,
  });
  const roofPaint = refined ? paint.clone() : paint;
  if (refined) {
    roofPaint.side = THREE.DoubleSide;
    roofPaint.clearcoat = .25;
    roofPaint.clearcoatRoughness = .23;
    roofPaint.specularIntensity = .48;
    roofPaint.roughness = .34;
  }
  const roof = roofSkin([
    [.54,1.17,1.115,.55],[.39,1.222,1.156,.59],[.18,1.234,1.175,.615],
    [-.05,1.222,1.159,.616],[-.30,1.208,1.137,.603],[-.45,1.163,1.104,.59],
  ], roofPaint);
  rig.add(roof, roofSkin([
    [-.45,1.164,1.104,.587],[-.65,1.05,1.005,.57],[-.83,.945,.93,.54],[-1.04,.873,.869,.48],
  ], glass));
  const trim = new THREE.MeshStandardMaterial({ color: 0x26292d, roughness: refined ? .55 : .33 });
  for (const sign of [-1,1]) {
    const points = [
      [sign*.737,.845,.924],[sign*.55,1.115,.54],[sign*.59,1.156,.39],
      [sign*.615,1.175,.18],[sign*.616,1.159,-.05],[sign*.603,1.137,-.30],
      [sign*.59,1.104,-.45],[sign*.679,.894,-.69],[sign*.753,.844,-.49],
    ];
    const triangles = points.slice(2).flatMap((_, index) => [0,index+1,index+2]);
    if (refined) {
      points[7] = [sign*.682,.873,-.80];
      points[8][1] = .851;
      const sail = surface([points[5],points[6],points[7],
        [sign*.586,1.000,-.75],[sign*.615,.879,-1.047]], [0,1,3,1,2,3,2,4,3], roofPaint);
      sail.castShadow = true;
      rig.add(sail);
    }
    rig.add(surface(points, triangles, glass));
    for (let i=0; i<points.length; i++) {
      const a=new THREE.Vector3(...points[i]), b=new THREE.Vector3(...points[(i+1)%points.length]);
      const radius = refined ? .0075 : .013;
      const beam=new THREE.Mesh(new THREE.CylinderGeometry(radius,radius,a.distanceTo(b),6),trim);
      beam.position.copy(a).lerp(b,.5);
      beam.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),b.sub(a).normalize());
      beam.castShadow=true;
      rig.add(beam);
    }
  }
  if (refined) cabinDetail(rig);
}

export function streetShade() {
  // A building outside the visible frame throws a shade edge across the road.
  const blocker = new THREE.Mesh(
    new THREE.PlaneGeometry(120,90),
    new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, colorWrite: false, depthWrite: false }),
  );
  blocker.rotation.x = -Math.PI / 2;
  blocker.position.set(53.6,4,0);
  blocker.castShadow = true;
  return blocker;
}
