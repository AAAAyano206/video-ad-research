import * as THREE from "three";
import { Reflector } from "three/addons/objects/Reflector.js";

function buildCove() {
  // Revolving a cove profile gives both directions of the orbit a seamless room.
  const profile = [new THREE.Vector2(11.2, -.005)];
  for (let i = 1; i <= 24; i++) {
    const t = i * (Math.PI / 2) / 24;
    profile.push(new THREE.Vector2(11.2 + 2.9 * Math.sin(t), 2.9 * (1 - Math.cos(t))));
  }
  profile.push(new THREE.Vector2(14.1, 9), new THREE.Vector2(11, 12), new THREE.Vector2(0, 12));
  const material = new THREE.ShaderMaterial({
    uniforms: {
      surround: { value: new THREE.Color(0x263443) },
      halo: { value: new THREE.Color(0x7e95ab) },
      gleam: { value: new THREE.Color(0xa2a8b3) },
    },
    side: THREE.DoubleSide,
    vertexShader: `
      varying vec3 stagePosition;
      void main() {
        stagePosition = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }
    `,
    fragmentShader: `
      uniform vec3 surround;
      uniform vec3 halo;
      uniform vec3 gleam;
      varying vec3 stagePosition;
      void main() {
        vec2 direction = normalize(stagePosition.xz + vec2(.0001));
        float aimed = dot(direction, normalize(vec2(-.82, .55)));
        float pooled = exp(-pow((stagePosition.y - .3) / 2.8, 2.));
        float spill = exp(-pow((stagePosition.y - 2.4) / 3.75, 2.));
        float rise = smoothstep(-.2, 2.3, stagePosition.y);
        vec3 rgb = mix(surround, halo, pooled * (.35 + .43 * smoothstep(-.15, 1., aimed)));
        rgb += gleam * (spill * .12);
        rgb *= mix(.75, 1., rise);
        // Match the darkest part of the cove to the adjacent physical floor.
        rgb *= mix(.70, 1., smoothstep(0., 1.1, stagePosition.y));
        gl_FragColor = vec4(rgb, 1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  return new THREE.Mesh(new THREE.LatheGeometry(profile, 144), material);
}

function makeFloorReflection() {
  const dimensions = new THREE.Vector2(384, 256);
  const shader = {
    name: "PolishedStudioFloor",
    uniforms: {
      ...Reflector.ReflectorShader.uniforms,
      pixels: { value: dimensions },
    },
    vertexShader: `
      uniform mat4 textureMatrix;
      varying vec4 reflectionAt;
      varying vec3 worldAt;
      void main() {
        reflectionAt = textureMatrix * vec4(position, 1.);
        worldAt = (modelMatrix * vec4(position, 1.)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }
    `,
    fragmentShader: `
      uniform sampler2D tDiffuse;
      uniform vec2 pixels;
      varying vec4 reflectionAt;
      varying vec3 worldAt;

      void main() {
        vec2 location = reflectionAt.xy / reflectionAt.w;
        float softness = mix(1.4, 2.6, smoothstep(1.5, 5.0, length(worldAt.xz)));
        vec2 offset = softness / pixels;
        vec3 reflected = vec3(0.);
        // A tent blur softens small rim highlights without repeating the reflected silhouette.
        for (int y = -1; y <= 1; y++) {
          for (int x = -1; x <= 1; x++) {
            float weight = (2. - abs(float(x))) * (2. - abs(float(y))) / 16.;
            reflected += texture2D(tDiffuse, location + offset * vec2(x, y)).rgb * weight;
          }
        }
        float fade = 1. - smoothstep(1.85, 5.2, length(worldAt.xz));
        float grazing = 1. - clamp(normalize(cameraPosition - worldAt).y, 0., 1.);
        gl_FragColor = vec4(reflected, fade * mix(.10, .24, grazing * grazing));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  };
  const reflection = new Reflector(new THREE.CircleGeometry(5.4, 72), {
    textureWidth: dimensions.x,
    textureHeight: dimensions.y,
    multisample: 0,
    clipBias: .001,
    shader,
  });
  reflection.rotation.x = -Math.PI / 2;
  reflection.position.y = .0015;
  reflection.material.transparent = true;
  reflection.material.depthWrite = false;
  // Grounding shadows above this layer remain visible.
  reflection.renderOrder = -1;
  return reflection;
}

function studioSoftboxes(renderer) {
  const rig = new THREE.Scene();
  rig.background = new THREE.Color(0x526478);
  const boxes = [
    // Long roof light, broad front-side light and blue rim strip.
    { location: [0, 5.5, .7], size: [6.6, 2.3], color: [3.6, 3.65, 3.68] },
    { location: [-4.5, 3.3, .8], size: [5.2, 1.9], color: [2.2, 2.44, 2.8] },
    { location: [4.5, 3.6, -1.8], size: [3.6, 2.6], color: [2.05, 2.16, 2.3] },
    { location: [1, 2.5, 5.9], size: [2.8, 1.2], color: [1.85, 1.54, 1.26] },
    { location: [.8, 4, -5.5], size: [4.5, .85], color: [2.65, 2.83, 3.15] },
  ];
  for (const { location, size, color } of boxes) {
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(...size), new THREE.MeshBasicMaterial({
      color: new THREE.Color().setRGB(...color),
      side: THREE.DoubleSide,
    }));
    panel.position.set(...location);
    panel.lookAt(0, .9, 0);
    rig.add(panel);
  }
  const probe = new THREE.PMREMGenerator(renderer);
  const target = probe.fromScene(rig, .04, .1, 20, { size: 192 });
  probe.dispose();
  for (const panel of rig.children) {
    panel.geometry.dispose();
    panel.material.dispose();
  }
  return target;
}

export function makeStudio({ stage, floor, renderer }) {
  floor.receiveShadow = true;
  floor.geometry.dispose();
  floor.geometry = new THREE.CircleGeometry(12.1, 96);
  floor.material.color.setHex(0x667786);
  floor.material.roughness = .46;
  floor.material.clearcoat = .20;
  floor.material.normalScale.setScalar(.18);
  const reflection = makeFloorReflection();
  stage.add(buildCove(), reflection);
  const environment = studioSoftboxes(renderer);
  return { background: new THREE.Color(0x263443), fog: null, environment, reflection };
}
