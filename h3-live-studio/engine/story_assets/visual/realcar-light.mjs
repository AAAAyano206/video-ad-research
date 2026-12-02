import * as THREE from "three";

const streetDirect = THREE.ShaderChunk.lights_fragment_begin.replace(
  "getDirectionalLightInfo( directionalLight, directLight );",
  `getDirectionalLightInfo( directionalLight, directLight );
   #if UNROLLED_LOOP_INDEX == 0
     vec2 groundRay = vStreetWorld.xz + vStreetWorld.y * streetSunSlope;
     float d = dot(groundRay, streetShadeLine.xy) + streetShadeLine.z;
     directLight.color *= smoothstep(-0.024, 0.024, d);
   #endif`,
);

export function streetShadow() {
  const line = { value: new THREE.Vector3(0, 0, 1) };
  const sunSlope = { value: new THREE.Vector2() };

  return {
    clear() {
      line.value.set(0, 0, 1);
      sunSlope.value.set(0, 0);
    },

    attach(material) {
      material.onBeforeCompile = shader => {
        Object.assign(shader.uniforms, { streetShadeLine: line, streetSunSlope: sunSlope });
        shader.vertexShader = `varying vec3 vStreetWorld;\n${shader.vertexShader}`.replace(
          "#include <worldpos_vertex>",
          "#include <worldpos_vertex>\nvStreetWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;",
        );
        shader.fragmentShader =
          `varying vec3 vStreetWorld;\nuniform vec3 streetShadeLine;\nuniform vec2 streetSunSlope;\n${shader.fragmentShader}`
            .replace("#include <lights_fragment_begin>", streetDirect);
        if (material.userData.streetGlazing) {
          shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", `
            // The side glass darkens toward grazing incidence and transmits
            // more of the interior near a square-on view.
            float face = clamp(abs(dot(normal, normalize(vViewPosition))), 0.0, 1.0);
            diffuseColor.a = opacity + (1.0 - opacity) * pow(1.0 - face, 3.0) * 0.80;
            #include <opaque_fragment>
          `);
        }
      };
      material.customProgramCacheKey = () => material.userData.streetGlazing ? "street-shadow-glazing" : "street-shadow";
      material.needsUpdate = true;
    },

    // Project the marked road boundary onto the ground, then use the same
    // boundary below every light ray. A panel on the car can enter sun before
    // its tire. The normal points toward the bright bottom of the shot.
    align(camera, firstY, secondY, direction) {
      const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
      const point = (x, y) => {
        const cameraRay = new THREE.Vector3(x * 2 - 1, 1 - y * 2, 0.5).unproject(camera);
        const ray = new THREE.Ray(camera.position, cameraRay.sub(camera.position).normalize());
        return ray.intersectPlane(ground, new THREE.Vector3());
      };
      camera.updateMatrixWorld();
      const a = point(0.125, firstY);
      const b = point(0.875, secondY);
      const lit = point(0.5, 0.995);
      if (!a || !b || !lit) {
        line.value.set(0, 0, 1);
        return;
      }
      const normal = new THREE.Vector2(b.z - a.z, a.x - b.x).normalize();
      if (normal.dot(new THREE.Vector2(lit.x - a.x, lit.z - a.z)) < 0) normal.negate();
      line.value.set(normal.x, normal.y, -normal.dot(new THREE.Vector2(a.x, a.z)));
      sunSlope.value.set(-direction.x / direction.y, -direction.z / direction.y);
    },
  };
}

export function addStreetContact(group) {
  const textureCanvas = document.createElement("canvas");
  textureCanvas.width = textureCanvas.height = 128;
  const ctx = textureCanvas.getContext("2d");
  const fade = ctx.createRadialGradient(64, 64, 22, 64, 64, 64);
  fade.addColorStop(0, "#111922c9");
  fade.addColorStop(.66, "#111922a0");
  fade.addColorStop(1, "#11192200");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 128, 128);
  const texture = new THREE.CanvasTexture(textureCanvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.MeshBasicMaterial({
    map: texture, transparent: true, depthWrite: false, toneMapped: false,
  });
  const strip = new THREE.Mesh(new THREE.PlaneGeometry(2.05, 5.05), material);
  strip.rotation.x = -Math.PI / 2;
  strip.position.set(0, 0.004, -0.10);
  strip.renderOrder = 1;
  group.add(strip);
  return { texture, material };
}
