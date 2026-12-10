### human-generated readme

this demo was one-shot by qwen4-35b-a3b ud-q4kxl with a 256k token context window.

live at [https://k-olya.github.io/fireship-horse-qwen4-35b/](https://k-olya.github.io/fireship-horse-qwen4-35b/)

it uses fireship's 3d horse prompt:

```
Create a realistic interactive 3D horse with Three.js. Make no mistakes.
```

the result looks amazing at first glance, but the trick is that qwen downloaded some CC BY 4.0 models from the internet rather than made them from scratch. however, considering the following things:
1) it wasn't explicitly forbidden
2) qwen4-35b can create ok-ish 3d models when asked
3) it did credit the author properly
4) the end result rivals the best llms out there
5) creating a better horse-generating llm likely involves including those same 3d models in the training dataset anyway

i call it "adequately assessing capabilities and creatively using tools at hand" rather than cheating


_AI from now on_

# 🐴 Interactive 3D Horse — Three.js

A realistic, interactive 3D horse in the browser. Built with [Three.js](https://threejs.org)
(r160, vendored locally — **no build step, no CDN, works offline**).

The horses are fully rigged, PBR-textured glTF models with six baked animation
clips (idle, walk, trot, gallop, graze, rear), rendered in an atmospheric
outdoor scene with a physical sky, real-time shadows and image-based lighting
generated from the sky itself. Four of them are CC BY 4.0 models from
vinish.dev; the fifth, **Generated Bay Horse**, is authored procedurally —
mesh, textures, rig and animations by `tools/horse/gen_horse.py`
(Blender as a Python module), not downloaded.

| Human-made “Bay Horse” (CC BY 4.0, vinish.dev) | Generated Bay Horse (made by `tools/horse/gen_horse.py`) |
| --- | --- |
| ![](docs/screenshot-bay-horse.png) | ![](docs/screenshot-generated-bay.png) |

## Quick start

The page loads local ES modules and `.glb` files, so it must be served over
HTTP (browsers block both on `file://` URLs). From this folder run **either**:

```bash
./start.sh            # serves on http://localhost:8000
```

```bash
python3 -m http.server 8000     # or any static server, e.g. `npx serve`
```

Then open <http://localhost:8000>.

## Controls

| Action                | How                                              |
| --------------------- | ------------------------------------------------ |
| Orbit the camera      | drag (touch: one finger)                         |
| Zoom                  | scroll wheel / pinch                             |
| Play an animation     | bottom bar buttons or keys **1–6**               |
| Make the horse rear   | click/tap the horse (also key **6**)             |
| Switch breed          | top-right dropdown (4 CC BY 4.0 + 1 generated)  |
| Move the sun          | top-right slider (sky, light, shadows & IBL update live) |
| Auto-rotate           | top-right toggle (off by default if you prefer reduced motion) |

Animations cross-fade smoothly. **Rear** plays once and then settles back to
idle on its own.

## What's inside

- **5 horses** — the "Horse pack" by vinish.dev (Bay, Arabian, Friesian,
  Palomino — each ~100k triangles, 32-bone skeleton, 6 looping clips, PBR
  textures with clearcoat, CC BY 4.0) plus a bay horse made from scratch by
  the generator script: anatomical surfaces lofted from cross-section
  stations, voxel-remeshed and smoothed (~127k triangles), a 25-bone skeleton
  with automatic skin weights, PBR textures baked from procedural
  position-masked shading (mottled bay coat, black points, mane/tail/hoof
  masks, baked ambient occlusion) and six clips baked from procedural gaits
  (IK foot targets for walk/trot/gallop, FK neck/head/tail, real-world scale:
  metres, hooves on y = 0, facing +Z).
- **Scene** — Preetham physical sky, ACES filmic tone mapping, PCF soft
  shadows, sky-derived environment map (`PMREMGenerator`), procedural
  tileable-noise ground with gentle hills, worn dirt patch, 320 instanced
  grass tufts and scattered rocks.
- **Interaction** — `OrbitControls` with damping, raycast click/tap on the
  horse, hover cursor, keyboard shortcuts, responsive glass UI, loading
  screen with progress, graceful errors (no WebGL, `file://`, load failures,
  context loss).
- **Robustness** — deterministic seeded randomness, GPU resources disposed on
  breed switch, delta-time clamping, pixel ratio capped at 2.

## Project structure

```
index.html            page, import map, UI shell, boot guards
css/style.css         UI styling
js/main.js            the whole app (single commented ES module)
models/*.glb          4 horse models (CC BY 4.0, see below)
models/horse-bay.glb  the self-made horse (mesh + textures + rig + 6 clips)
tools/horse/          gen_horse.py — the Blender/bpy generator for that model
vendor/three/         Three.js r160 + OrbitControls, GLTFLoader, Sky,
                      BufferGeometryUtils (MIT)
start.sh              tiny convenience server script
```

## Credits & licence

Horse models: **“Bay Horse”, “Arabian Horse”, “Friesian Horse” and
“Palomino Horse”** by [vinish.dev](https://vinish.dev/free-3d-models/horses),
licensed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
(free for personal and commercial use with attribution — the credit line is
also shown in the app and embedded in each file's `asset.copyright`).

The fifth horse, **Generated Bay Horse**, its textures, rig and animations
were **generated procedurally** for this demo by `tools/horse/gen_horse.py`
(Blender as a Python module); a copy of one of the vinish.dev models was
used only as an anatomical proportion reference while tuning the generator.

Three.js is licensed under the MIT licence. Everything else in this repo was
made for this demo and is provided as-is.
