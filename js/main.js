/* ------------------------------------------------------------------ */
/*  Interactive 3D Horse — Three.js                                    */
/*                                                                     */
/*  Loads rigged horse models (glTF): the "Horse pack" by vinish.dev   */
/*  (CC BY 4.0) plus one bay horse generated procedurally by           */
/*  tools/horse/gen_horse.py, rendered in an atmospheric outdoor scene */
/*  with a physical sky, and exposes animated gaits, breed switching,  */
/*  a live sun and full orbit-camera interaction.                      */
/*                                                                     */
/*  No build step: plain ES modules, Three.js vendored in ./vendor.    */
/*  Must be served over HTTP (see README.md / start.sh).               */
/* ------------------------------------------------------------------ */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/* ------------------------------------------------------------------ */
/*  Configuration                                                       */
/* ------------------------------------------------------------------ */

const BREEDS = [
  {
    id: 'bay',
    name: 'Bay Horse',
    file: 'models/bay-horse.glb',
    blurb: 'Bay riding horse with black points, a white star and one white sock.',
    height: '1.63 m at the withers',
  },
  {
    id: 'arabian',
    name: 'Arabian Horse',
    file: 'models/arabian-horse.glb',
    blurb: 'Dapple grey Arabian with a dished face, arched neck and high tail.',
    height: '1.50 m at the withers',
  },
  {
    id: 'friesian',
    name: 'Friesian Horse',
    file: 'models/friesian-horse.glb',
    blurb: 'Black carriage horse with a long wavy mane, tail and feathered legs.',
    height: '1.60 m at the withers',
  },
  {
    id: 'palomino',
    name: 'Palomino Horse',
    file: 'models/palomino-horse.glb',
    blurb: 'Golden palomino with a cream mane and tail, a blaze and white socks.',
    height: '1.55 m at the withers',
  },
  {
    id: 'generated-bay',
    name: 'Generated Bay Horse',
    file: 'models/horse-bay.glb',
    blurb: 'Procedurally generated bay horse — mesh, textures, rig and all six clips authored in Blender for this demo.',
    height: '1.60 m at the withers',
    credits: 'Generated Bay Horse — model, textures and animations generated procedurally for this demo (tools/horse/gen_horse.py).',
  },
];

const ANIMATIONS = [
  { id: 'Idle', key: '1' },
  { id: 'Walk', key: '2' },
  { id: 'Trot', key: '3' },
  { id: 'Gallop', key: '4' },
  { id: 'Graze', key: '5' },
  { id: 'Rear', key: '6' },
];

const SUN_AZIMUTH = 128;        // degrees, fixed; the slider drives elevation
const DEFAULT_SUN_ELEVATION = 34;

/* ------------------------------------------------------------------ */
/*  State                                                               */
/* ------------------------------------------------------------------ */

let renderer, scene, camera, controls, pmrem;
let sky, sunLight, hemiLight;
let groundMesh, wornDecal, tuftMesh;
let current = null;             // { root, mixer, actions, breed, height, credits }
let currentAction = null;
let currentAnimName = null;
let firstLoad = true;
let loadToken = 0;
let envRT = null;
let envTimer = 0;
const sunDir = new THREE.Vector3();
const loader = new GLTFLoader();
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const clock = new THREE.Clock();

const dom = {};

/* ------------------------------------------------------------------ */
/*  Small utilities                                                     */
/* ------------------------------------------------------------------ */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const clamp01 = (v) => clamp(v, 0, 1);

function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

/**
 * Deterministic, tileable 2D value noise. `fbm(u, v)` takes coordinates
 * in [0, 1) and wraps seamlessly, so textures can be repeated.
 */
function createTileableNoise(seed, baseCells) {
  const rand = mulberry32(seed);
  const levels = [];
  for (let o = 0; o < 6; o++) {
    const cells = baseCells << o;
    const vals = new Float32Array(cells * cells);
    for (let i = 0; i < vals.length; i++) vals[i] = rand();
    levels.push({ cells, vals });
  }

  function sample(level, x, y) {
    const c = level.cells;
    const vals = level.vals;
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const xf = x - xi;
    const yf = y - yi;
    const u = xf * xf * (3 - 2 * xf);
    const v = yf * yf * (3 - 2 * yf);
    const w = (ix, iy) => vals[(((iy % c) + c) % c) * c + (((ix % c) + c) % c)];
    const a = w(xi, yi);
    const b = w(xi + 1, yi);
    const d = w(xi, yi + 1);
    const e = w(xi + 1, yi + 1);
    return a + (b - a) * u + (d - a) * v + (a - b - d + e) * u * v;
  }

  return {
    fbm(u, v, octaves = 4) {
      let sum = 0;
      let amp = 0.5;
      let norm = 0;
      for (let o = 0; o < octaves; o++) {
        const level = levels[o];
        sum += amp * sample(level, u * level.cells, v * level.cells);
        norm += amp;
        amp *= 0.5;
      }
      return sum / norm;
    },
  };
}

/** World-space ground elevation: flat under the horse, gentle hills away. */
const groundNoise = createTileableNoise(9121, 16);

function groundHeightAt(x, z) {
  const r = Math.hypot(x, z);
  const flat = smoothstep(2.6, 7.5, r);
  const n = groundNoise.fbm(x * 0.045 + 0.37, z * 0.045 + 0.71, 4);
  return (n - 0.5) * 1.15 * flat;
}

/* ------------------------------------------------------------------ */
/*  Renderer / scene / camera                                           */
/* ------------------------------------------------------------------ */

function initRenderer() {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.92;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.setAttribute(
    'aria-label', 'Interactive 3D horse. Drag to orbit, scroll to zoom, click the horse to make it rear.',
  );
  document.getElementById('viewport').appendChild(renderer.domElement);

  renderer.domElement.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    window.__showFatal('The WebGL context was lost. Please reload the page.');
  });
}

function initScene() {
  scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0xd4e2ee, 14, 42);

  camera = new THREE.PerspectiveCamera(
    45, window.innerWidth / window.innerHeight, 0.1, 300,
  );
  camera.position.set(2.9, 1.9, 3.6);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.15, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 1.6;
  controls.maxDistance = 14;
  controls.maxPolarAngle = Math.PI * 0.495;   // never go below the horizon
  controls.autoRotate = dom.autorotateToggle.checked;
  controls.autoRotateSpeed = 0.8;
  controls.update();

  pmrem = new THREE.PMREMGenerator(renderer);

  // Physical sky dome.
  sky = new Sky();
  sky.scale.setScalar(350);
  const u = sky.material.uniforms;
  u.turbidity.value = 3.2;
  u.rayleigh.value = 2.4;
  u.mieCoefficient.value = 0.005;
  u.mieDirectionalG.value = 0.82;
  scene.add(sky);

  // Sun (directional, shadow casting) + soft sky/ground bounce.
  sunLight = new THREE.DirectionalLight(0xfff2df, 3.1);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 6;
  sunLight.shadow.camera.far = 46;
  sunLight.shadow.bias = -0.0004;
  sunLight.shadow.normalBias = 0.03;
  scene.add(sunLight, sunLight.target);

  hemiLight = new THREE.HemisphereLight(0xbdd7f4, 0x8a7f63, 0.5);
  scene.add(hemiLight);
}

function setSun(elevationDeg) {
  const elev = THREE.MathUtils.degToRad(elevationDeg);
  const azim = THREE.MathUtils.degToRad(SUN_AZIMUTH);
  sunDir.setFromSphericalCoords(1, Math.PI / 2 - elev, azim);

  sky.material.uniforms.sunPosition.value.copy(sunDir);
  sunLight.position.copy(sunDir).multiplyScalar(22);

  // Warm and dim the sun as it approaches the horizon. The floor keeps a
  // little directional punch at sunset so shadows stay readable.
  const t = clamp01(elevationDeg / 55);          // 0 = horizon, 1 = high sun
  sunLight.color.lerpColors(new THREE.Color(0xff8f3d), new THREE.Color(0xfff2df), t);
  sunLight.intensity = 2.3 + 2.0 * t;
  hemiLight.intensity = 0.30 + 0.22 * t;
  scene.fog.color.lerpColors(new THREE.Color(0xe9c49b), new THREE.Color(0xd4e2ee), t);

  // Keep the shadow box tight for high sun, wide for long sunset shadows.
  const bound = clamp(2.2 + 3.6 / Math.tan(elev), 3.6, 16);
  const sc = sunLight.shadow.camera;
  sc.left = -bound;
  sc.right = bound;
  sc.top = bound;
  sc.bottom = -bound;
  sc.updateProjectionMatrix();
}

/** Re-render the sky into an environment map for PBR reflections/ambient. */
function updateEnvironment() {
  const envScene = new THREE.Scene();
  envScene.add(sky);                       // temporarily move the sky…
  const rt = pmrem.fromScene(envScene);
  scene.add(sky);                          // …and put it straight back
  if (envRT) envRT.dispose();
  envRT = rt;
  scene.environment = rt.texture;
}

function scheduleEnvironmentUpdate() {
  clearTimeout(envTimer);
  envTimer = setTimeout(updateEnvironment, 160);
}

/* ------------------------------------------------------------------ */
/*  Environment: ground, worn patch, grass tufts, rocks                 */
/* ------------------------------------------------------------------ */

function createGroundTexture(size = 1024) {
  const rand = mulberry32(1337);
  const patches = createTileableNoise(11, 12);   // large grass colour patches
  const fine = createTileableNoise(29, 32);      // finer variation
  const dirt = createTileableNoise(53, 5);       // dirt patch mask

  // Pass 1: noise colour blend at half resolution…
  const half = size / 2;
  const cvA = document.createElement('canvas');
  cvA.width = cvA.height = half;
  const ctxA = cvA.getContext('2d');
  const imgA = ctxA.createImageData(half, half);
  const dA = imgA.data;

  const grassDark = [56, 80, 39];
  const grassMid = [95, 115, 55];
  const grassDry = [146, 138, 82];
  const dirtCol = [121, 99, 71];

  for (let y = 0; y < half; y++) {
    const v = y / half;
    for (let x = 0; x < half; x++) {
      const uu = x / half;
      const t = clamp01(patches.fbm(uu, v, 4) * 0.72 + fine.fbm(uu, v, 2) * 0.28);
      const dm = smoothstep(0.56, 0.8, dirt.fbm(uu, v, 3)) * 0.85;

      let r, g, b;
      if (t < 0.55) {
        const k = t / 0.55;
        r = lerp(grassDark[0], grassMid[0], k);
        g = lerp(grassDark[1], grassMid[1], k);
        b = lerp(grassDark[2], grassMid[2], k);
      } else {
        const k = (t - 0.55) / 0.45;
        r = lerp(grassMid[0], grassDry[0], k);
        g = lerp(grassMid[1], grassDry[1], k);
        b = lerp(grassMid[2], grassDry[2], k);
      }
      const i = (y * half + x) * 4;
      dA[i] = lerp(r, dirtCol[0], dm);
      dA[i + 1] = lerp(g, dirtCol[1], dm);
      dA[i + 2] = lerp(b, dirtCol[2], dm);
      dA[i + 3] = 255;
    }
  }
  ctxA.putImageData(imgA, 0, 0);

  // Pass 2: smooth upscale + per-pixel speckle grain.
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const ctx = cv.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(cvA, 0, 0, size, size);

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const sp = (rand() - 0.5) * 15;
    d[i] = clamp(d[i] + sp, 0, 255);
    d[i + 1] = clamp(d[i + 1] + sp, 0, 255);
    d[i + 2] = clamp(d[i + 2] + sp * 0.7, 0, 255);
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(10, 10);
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return tex;
}

function createWornPatchTexture(size = 512) {
  const rand = mulberry32(777);
  const breakup = createTileableNoise(77, 8);
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const uu = x / size;
      const dx = (uu - 0.5) * 2;
      const dy = (v - 0.5) * 2;
      const dist = Math.hypot(dx, dy);
      const wobble = (breakup.fbm(uu, v, 3) - 0.5) * 0.6;
      const alpha = smoothstep(1.0, 0.35, dist + wobble);
      const shade = 0.8 + breakup.fbm(uu + 0.21, v + 0.44, 2) * 0.4;
      const i = (y * size + x) * 4;
      d[i] = 108 * shade;
      d[i + 1] = 92 * shade;
      d[i + 2] = 68 * shade;
      d[i + 3] = alpha * 225 * (0.8 + rand() * 0.2);
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createGrassTuftTexture(size = 256) {
  const rand = mulberry32(4242);
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const ctx = cv.getContext('2d');

  const blades = 64;
  for (let i = 0; i < blades; i++) {
    const bx = 22 + rand() * (size - 44);
    const by = size - 3 - rand() * 9;
    const h = 80 + rand() * 150;
    const lean = (rand() - 0.5) * 92;
    const w = 3 + rand() * 4.5;
    const hue = 76 + rand() * 32;
    const sat = 30 + rand() * 26;
    const litBase = 15 + rand() * 9;
    const litTip = litBase + 13 + rand() * 13;

    const grad = ctx.createLinearGradient(0, by, 0, by - h);
    grad.addColorStop(0, `hsl(${hue}, ${sat}%, ${litBase}%)`);
    grad.addColorStop(1, `hsl(${hue}, ${sat}%, ${litTip}%)`);
    ctx.fillStyle = grad;

    ctx.beginPath();
    ctx.moveTo(bx - w / 2, by);
    ctx.quadraticCurveTo(bx + lean * 0.25 - w * 0.2, by - h * 0.55, bx + lean, by - h);
    ctx.quadraticCurveTo(bx + lean * 0.25 + w * 0.2, by - h * 0.55, bx + w / 2, by);
    ctx.closePath();
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createEnvironmentProps() {
  // --- ground -------------------------------------------------------
  const groundGeo = new THREE.PlaneGeometry(80, 80, 120, 120);
  groundGeo.rotateX(-Math.PI / 2);
  const pos = groundGeo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    pos.setY(i, groundHeightAt(pos.getX(i), pos.getZ(i)));
  }
  groundGeo.computeVertexNormals();

  const groundMat = new THREE.MeshStandardMaterial({
    map: createGroundTexture(),
    roughness: 0.96,
    metalness: 0,
    envMapIntensity: 0.55,   // keep the ground from washing out in ambient
  });
  groundMesh = new THREE.Mesh(groundGeo, groundMat);
  groundMesh.receiveShadow = true;
  scene.add(groundMesh);

  // --- worn dirt patch where the horse stands ------------------------
  const decalGeo = new THREE.PlaneGeometry(4.4, 4.4);
  decalGeo.rotateX(-Math.PI / 2);
  const decalMat = new THREE.MeshStandardMaterial({
    map: createWornPatchTexture(),
    transparent: true,
    depthWrite: false,
    roughness: 1,
    metalness: 0,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  wornDecal = new THREE.Mesh(decalGeo, decalMat);
  wornDecal.position.y = 0.015;
  wornDecal.renderOrder = 1;
  wornDecal.receiveShadow = true;
  scene.add(wornDecal);

  // --- grass tufts (two crossed alpha-tested planes, instanced) ------
  const blade = new THREE.PlaneGeometry(1, 1);
  blade.translate(0, 0.5, 0);
  const blade2 = blade.clone();
  blade2.rotateY(Math.PI / 2);
  const tuftGeo = mergeGeometries([blade, blade2]);

  const tuftMat = new THREE.MeshStandardMaterial({
    map: createGrassTuftTexture(),
    alphaTest: 0.45,
    side: THREE.DoubleSide,
    roughness: 0.9,
    metalness: 0,
  });

  const COUNT = 560;
  tuftMesh = new THREE.InstancedMesh(tuftGeo, tuftMat, COUNT);
  const rand = mulberry32(20261209);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  let placed = 0;
  while (placed < COUNT) {
    const a = rand() * Math.PI * 2;
    const r = 1.5 + Math.sqrt(rand()) * 16.5;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    dummy.position.set(x, groundHeightAt(x, z) - 0.02, z);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    const s = 0.18 + rand() * 0.34;
    dummy.scale.set(s * (0.8 + rand() * 0.4), s, s * (0.8 + rand() * 0.4));
    dummy.updateMatrix();
    tuftMesh.setMatrixAt(placed, dummy.matrix);
    color.setHSL(0.23 + rand() * 0.07, 0.42 + rand() * 0.22, 0.3 + rand() * 0.17);
    tuftMesh.setColorAt(placed, color);
    placed++;
  }
  tuftMesh.instanceMatrix.needsUpdate = true;
  if (tuftMesh.instanceColor) tuftMesh.instanceColor.needsUpdate = true;
  scene.add(tuftMesh);

  // --- a few scattered rocks ------------------------------------------
  const rockMat = new THREE.MeshStandardMaterial({
    color: 0x8f887c,
    roughness: 0.95,
    metalness: 0,
    flatShading: true,
  });
  for (let i = 0; i < 10; i++) {
    const geo = new THREE.IcosahedronGeometry(1, 1);
    const p = geo.attributes.position;
    for (let v = 0; v < p.count; v++) {
      p.setXYZ(
        v,
        p.getX(v) * (0.72 + rand() * 0.55),
        p.getY(v) * (0.58 + rand() * 0.42),
        p.getZ(v) * (0.72 + rand() * 0.55),
      );
    }
    geo.computeVertexNormals();
    const rock = new THREE.Mesh(geo, rockMat);
    const a = rand() * Math.PI * 2;
    const r = 2.6 + rand() * 8.5;
    const s = 0.06 + rand() * 0.17;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    rock.position.set(x, groundHeightAt(x, z) + s * 0.22, z);
    rock.rotation.set(rand() * Math.PI, rand() * Math.PI, rand() * Math.PI);
    rock.scale.set(s * (0.8 + rand() * 0.6), s, s * (0.8 + rand() * 0.6));
    rock.castShadow = true;
    rock.receiveShadow = true;
    scene.add(rock);
  }
}

/* ------------------------------------------------------------------ */
/*  Horse loading / lifecycle                                           */
/* ------------------------------------------------------------------ */

function disposeObject(root) {
  root.traverse((o) => {
    if (o.isMesh || o.isSkinnedMesh) {
      o.geometry?.dispose();
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mats) {
        if (!m) continue;
        for (const key of Object.keys(m)) {
          const value = m[key];
          if (value && value.isTexture) value.dispose();
        }
        m.dispose();
      }
      o.skeleton?.dispose();
    }
  });
}

/**
 * Bounding box from the raw (bind-pose) geometry, transformed by each mesh's
 * world matrix. Deterministic — unlike Box3.setFromObject, which trusts the
 * SkinnedMesh's cached bounding box/sphere (computed from skeleton bone
 * matrices that are only valid once the renderer/skeleton has been updated).
 */
function horseBounds(root) {
  const box = new THREE.Box3();
  const tmp = new THREE.Box3();
  root.updateWorldMatrix(true, true);
  root.traverse((o) => {
    if ((o.isMesh || o.isSkinnedMesh) && o.geometry) {
      if (o.geometry.boundingBox === null) o.geometry.computeBoundingBox();
      tmp.copy(o.geometry.boundingBox).applyMatrix4(o.matrixWorld);
      box.union(tmp);
    }
  });
  return box;
}

function disposeHorse() {
  if (!current) return;
  current.mixer.stopAllAction();
  scene.remove(current.root);
  disposeObject(current.root);
  current = null;
  currentAction = null;
  currentAnimName = null;
}

function installHorse(gltf, breed) {
  disposeHorse();

  const root = gltf.scene;
  root.traverse((o) => {
    if (o.isMesh || o.isSkinnedMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  scene.add(root);

  // The models stand on y=0 facing +Z; centre them on the origin in X/Z.
  const preBox = horseBounds(root);
  const center = preBox.getCenter(new THREE.Vector3());
  root.position.x -= center.x;
  root.position.z -= center.z;

  // SkinnedMesh caches its bounding box/sphere from the skeleton's bone
  // matrices. Those are only valid after the bones' world matrices and the
  // skeleton's boneMatrices exist — so refresh them here and drop any cache
  // that was computed too early (otherwise raycasts and framing get garbage).
  root.updateWorldMatrix(true, true);
  root.traverse((o) => {
    if (o.isSkinnedMesh) {
      o.skeleton?.update();
      o.boundingBox = null;
      o.boundingSphere = null;
    }
  });

  const box = horseBounds(root);

  const mixer = new THREE.AnimationMixer(root);
  const actions = {};
  for (const clip of gltf.animations) actions[clip.name] = mixer.clipAction(clip);

  // The rear is a one-shot move: play it once, then settle back to idle.
  if (actions.Rear) {
    actions.Rear.setLoop(THREE.LoopOnce);
    actions.Rear.clampWhenFinished = true;
  }
  mixer.addEventListener('finished', (e) => {
    if (current && e.action === current.actions.Rear && currentAnimName === 'Rear') {
      playAnimation('Idle', 0.6);
    }
  });

  current = {
    root,
    mixer,
    actions,
    breed,
    height: box.max.y,
    credits: gltf.asset?.copyright || breed.credits || `${breed.name} by vinish.dev, CC BY 4.0`,
  };

  playAnimation('Idle', 0);
  frameCamera();
  updateInfoPanel(breed);
}

async function loadBreed(breed) {
  const token = ++loadToken;
  dom.breedSelect.disabled = true;
  dom.loading.classList.remove('hidden');
  dom.loadingLabel.textContent = `Loading ${breed.name}…`;
  dom.progressFill.style.width = '0%';
  dom.progressText.textContent = '';

  try {
    const gltf = await loader.loadAsync(breed.file, (e) => {
      if (token !== loadToken || !e.lengthComputable) return;
      const pct = Math.round((e.loaded / e.total) * 100);
      dom.progressFill.style.width = `${pct}%`;
      dom.progressText.textContent = `${pct}%`;
    });

    if (token !== loadToken) {          // superseded by a newer request
      disposeObject(gltf.scene);
      return;
    }
    installHorse(gltf, breed);
  } catch (err) {
    if (token !== loadToken) return;
    console.error('Horse load failed:', err);
    window.__showFatal(
      `Could not load the model "${breed.file}". ` +
      (err?.message || String(err)) +
      ' — make sure the page is served over HTTP (see README.md).',
    );
    return;                              // the fatal overlay takes over
  } finally {
    if (token === loadToken) {
      dom.loading.classList.add('hidden');
      dom.breedSelect.disabled = false;
    }
  }
}

/* ------------------------------------------------------------------ */
/*  Animation                                                           */
/* ------------------------------------------------------------------ */

function playAnimation(name, fade = 0.5) {
  if (!current) return;
  const next = current.actions[name];
  if (!next) return;
  if (name === currentAnimName && currentAction === next && next.isRunning()) return;

  next.enabled = true;
  next.setEffectiveTimeScale(1);
  next.setEffectiveWeight(1);
  next.time = 0;
  if (currentAction && currentAction !== next && fade > 0) {
    currentAction.fadeOut(fade);
    next.fadeIn(fade);
  }
  next.play();

  currentAction = next;
  currentAnimName = name;
  updateAnimButtons();
}

/* ------------------------------------------------------------------ */
/*  Camera framing                                                      */
/* ------------------------------------------------------------------ */

function fitDistance(size) {
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const hFov = 2 * Math.atan(Math.tan(vFov / 2) * camera.aspect);
  const dH = (size.y * 0.5 * 1.35) / Math.tan(vFov / 2);
  const dW = (Math.max(size.x, size.z) * 0.5 * 1.25) / Math.tan(hFov / 2);
  return clamp(Math.max(dH, dW), 3.2, 9);
}

function frameCamera() {
  if (!current) return;
  const box = horseBounds(current.root);
  const size = box.getSize(new THREE.Vector3());
  controls.target.set(0, size.y * 0.5, 0);

  if (firstLoad) {
    firstLoad = false;
    const az = THREE.MathUtils.degToRad(38);
    const el = THREE.MathUtils.degToRad(11);
    const dir = new THREE.Vector3(
      Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el),
    );
    let dist = fitDistance(size);

    // The horse is long and its near side sits much closer to the camera than
    // its centre, so a single bounding-sphere fit can crop the head. Iterate:
    // project all eight bounding-box corners and pull back until they fit.
    const corners = [];
    for (const x of [box.min.x, box.max.x]) {
      for (const y of [box.min.y, box.max.y]) {
        for (const z of [box.min.z, box.max.z]) {
          corners.push(new THREE.Vector3(x, y, z));
        }
      }
    }
    const ndc = new THREE.Vector3();
    for (let i = 0; i < 12; i++) {
      camera.position.copy(controls.target).addScaledVector(dir, dist);
      camera.lookAt(controls.target);
      camera.updateMatrixWorld();
      let maxExtent = 0;
      for (const c of corners) {
        ndc.copy(c).project(camera);
        maxExtent = Math.max(maxExtent, Math.abs(ndc.x), Math.abs(ndc.y));
      }
      if (maxExtent <= 0.9) break;
      dist = Math.min(dist * (maxExtent / 0.9), 12);
    }
  }
  controls.update();
}

/* ------------------------------------------------------------------ */
/*  UI                                                                  */
/* ------------------------------------------------------------------ */

function cacheDom() {
  dom.viewport = document.getElementById('viewport');
  dom.breedSelect = document.getElementById('breed-select');
  dom.sunSlider = document.getElementById('sun-slider');
  dom.autorotateToggle = document.getElementById('autorotate-toggle');
  dom.animBar = document.getElementById('anim-bar');
  dom.breedBlurb = document.getElementById('breed-blurb');
  dom.credit = document.getElementById('credit');
  dom.controlsHint = document.getElementById('controls-hint');
  dom.loading = document.getElementById('loading');
  dom.loadingLabel = document.getElementById('loading-label');
  dom.progressFill = document.getElementById('progress-fill');
  dom.progressText = document.getElementById('progress-text');
}

function buildUI() {
  // Breed selector.
  for (const breed of BREEDS) {
    const opt = document.createElement('option');
    opt.value = breed.id;
    opt.textContent = breed.name;
    dom.breedSelect.appendChild(opt);
  }
  dom.breedSelect.value = BREEDS[0].id;
  dom.breedSelect.addEventListener('change', () => {
    const breed = BREEDS.find((b) => b.id === dom.breedSelect.value);
    if (breed && (!current || breed !== current.breed)) loadBreed(breed);
  });

  // Animation buttons.
  for (const anim of ANIMATIONS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn anim-btn';
    btn.dataset.anim = anim.id;
    btn.setAttribute('aria-label', `Play ${anim.id} animation`);
    const label = document.createElement('span');
    label.textContent = anim.id;
    const kbd = document.createElement('kbd');
    kbd.textContent = anim.key;
    btn.append(label, kbd);
    btn.addEventListener('click', () => playAnimation(anim.id));
    dom.animBar.appendChild(btn);
  }

  // Sun slider.
  dom.sunSlider.value = String(DEFAULT_SUN_ELEVATION);
  dom.sunSlider.addEventListener('input', () => {
    setSun(parseFloat(dom.sunSlider.value));
    scheduleEnvironmentUpdate();
  });

  // Auto-rotate.
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    dom.autorotateToggle.checked = false;
  }
  dom.autorotateToggle.addEventListener('change', () => {
    controls.autoRotate = dom.autorotateToggle.checked;
  });

  // Touch devices get a matching hint.
  if (window.matchMedia('(pointer: coarse)').matches) {
    dom.controlsHint.textContent =
      'Drag to orbit · pinch to zoom · tap the horse to make it rear';
  }
}

function updateAnimButtons() {
  for (const btn of dom.animBar.children) {
    btn.classList.toggle('active', btn.dataset.anim === currentAnimName);
  }
}

function updateInfoPanel(breed) {
  dom.breedBlurb.innerHTML =
    `<strong>${escapeHtml(breed.name)}</strong> — ${escapeHtml(breed.blurb)} ` +
    `${escapeHtml(breed.height)}.`;

  const creditText = current?.credits || '';
  dom.credit.innerHTML = 'Model: ' + escapeHtml(creditText).replace(
    /(https?:\/\/[^\s)]+)/g,
    (url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${escapeHtml(url.replace(/^https?:\/\//, ''))}</a>`,
  );
}

/* ------------------------------------------------------------------ */
/*  Pointer interaction: click the horse → rear, hover cursor           */
/* ------------------------------------------------------------------ */

function setPointerFromEvent(e) {
  pointerNDC.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointerNDC.y = -(e.clientY / window.innerHeight) * 2 + 1;
}

function initInteraction() {
  const canvas = renderer.domElement;
  let downX = 0;
  let downY = 0;
  let lastHover = 0;

  canvas.addEventListener('pointerdown', (e) => {
    downX = e.clientX;
    downY = e.clientY;
  });

  canvas.addEventListener('pointerup', (e) => {
    // A click/tap is a press that barely moved; anything else was an orbit
    // drag. (No time limit: slow devices may take a second to dispatch it.)
    const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
    if (moved > 6 || !current) return;

    setPointerFromEvent(e);
    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObject(current.root, true);
    if (hits.length > 0 && currentAnimName !== 'Rear') {
      playAnimation('Rear', 0.35);
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse' || !current) return;
    const now = performance.now();
    if (now - lastHover < 90) return;
    lastHover = now;
    setPointerFromEvent(e);
    raycaster.setFromCamera(pointerNDC, camera);
    const hit = raycaster.intersectObject(current.root, true).length > 0;
    canvas.style.cursor = hit ? 'pointer' : '';
  });

  // Keyboard shortcuts 1–6.
  window.addEventListener('keydown', (e) => {
    const t = e.target;
    if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const anim = ANIMATIONS.find((a) => a.key === e.key);
    if (anim) {
      playAnimation(anim.id);
      e.preventDefault();
    }
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });
}

/* ------------------------------------------------------------------ */
/*  Main loop                                                           */
/* ------------------------------------------------------------------ */

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (current) current.mixer.update(dt);
  controls.update();
  renderer.render(scene, camera);
}

/* ------------------------------------------------------------------ */
/*  Boot                                                                */
/* ------------------------------------------------------------------ */

function init() {
  cacheDom();

  try {
    initRenderer();
  } catch (err) {
    window.__showFatal(
      'WebGL could not be initialised. Please use a recent browser with hardware ' +
      'acceleration enabled. (' + (err?.message || err) + ')',
    );
    return false;
  }

  buildUI();
  initScene();
  setSun(DEFAULT_SUN_ELEVATION);
  createEnvironmentProps();
  updateEnvironment();
  initInteraction();

  window.__appStarted = true;
  return true;
}

if (init()) {
  animate();
  loadBreed(BREEDS[0]);
}