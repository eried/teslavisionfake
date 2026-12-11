# tesla-splat

Turn TeslaCam dashcam clips into a 3D scene you can walk around in — a Gaussian splat, optionally a textured mesh — and then watch a dark-gray Model Y drive the same path in a browser.

This is a **Windows-first starter pipeline** aimed at a laptop with an RTX 5070 Ti (12 GB). It is a wrapper around existing tools (FFmpeg, COLMAP, YOLO, Brush/Postshot, OpenMVS), not a new reconstruction algorithm. Drop clips in a folder, run a numbered menu, inspect each stage before continuing.

It is **not affiliated with Tesla, Inc.**

## What you need

- Windows 11
- A recent NVIDIA driver (R570 or newer — RTX 50-series needs this)
- An RTX 50-series GPU works only with **PyTorch built for CUDA 12.8+** (`cu128`). Older `cu124`/`cu126` wheels will error with `sm_120`.
- 12 GB of VRAM is enough for **one-minute chunks** at half resolution. It is not enough to rebuild a whole 10-minute drive as one model.
- Python 3.11 or 3.12 (3.13 may lack some wheels)

Copy this folder to the laptop (for example `C:\ts\tesla-splat` — short paths avoid Windows limits).

## Quick start

```powershell
# In the tesla-splat folder, once:
powershell -ExecutionPolicy Bypass -File setup.ps1

# Copy one short daytime drive (a SavedClips event is ideal) into input\
# Then:
.\Run.bat
```

`setup.ps1` creates a virtual environment, installs PyTorch (CUDA 12.8) and YOLO, and downloads [COLMAP 4.2.1](https://github.com/colmap/colmap/releases/tag/4.2.1), [Brush](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) and [OpenMVS](https://github.com/cdcseacave/openMVS/releases/tag/v2.4.0) into `tools\`.

Then use the numbered menu. After each stage, look at the files it wrote before you go on.

## Pipeline stages

| # | Stage | What it does | Where to look |
|---|--------|----------------|---------------|
| 1 | Ingest / camera map | Finds TeslaCam MP4s and guesses the camera from the filename. Edit `cameras.yaml` if a name is unusual. | `work/00_ingest/manifest.json` |
| 2 | Sync editor | A local webpage with all cameras in a grid, a shared timeline, and per-camera offsets (arrow keys / buttons, frame or millisecond). | `work/00_ingest/sync.json` |
| 3 | Range select | Same editor: press I / O (or the buttons) to mark in and out. Only that window is processed. | same `sync.json` |
| 4 | Frames | Extracts stills at 2 fps, half-res (longest edge 1280), applying your offsets. Splits the window into **~1-minute chunks**. | `work/chunk_XX/01_frames/` |
| 5 | Masks | Paints out your car (hood/body band, or a PNG you provide) and movers with YOLO segmentation. SAM 2 is optional and off. | `work/chunk_XX/02_masks/` (see `contact_sheet.jpg`) |
| 6 | Align | COLMAP treats the cameras as one rigid **rig**, starting from an **approximate** Model Y template in `cameras.yaml`, then refines it. | `work/chunk_XX/03_sparse/` (open in the COLMAP GUI) |
| 7 | Dense / mesh | **Optional, off by default.** OpenMVS dense cloud, mesh and texture (OBJ + maps). Slow. | `work/chunk_XX/04_dense/`, `05_mesh/` |
| 8 | Splat | Trains a Gaussian splat (Brush if present, else Postshot, else Nerfstudio **splatfacto** — never splatfacto-big). Caps at 4 million Gaussians. | `work/chunk_XX/06_splat/scene.ply` |
| 9 | Preview | Opens the contact sheet, the COLMAP GUI if possible, and SuperSplat’s editor. | — |
| 10 | Export | Copies the splat PLY, trajectory, and any textured mesh into one folder. | `work/chunk_XX/07_export/` |
| 11 | Replay | **Interactive browser viewer** (not a pre-rendered video). A dark-gray Model Y placeholder follows a blue path through the splat in real time. | `work/chunk_XX/08_replay/` |

`A` runs the default path (1–6 and 8–10), skipping the slow mesh and the replay. You can also run one stage from a prompt:

```text
.\Run.bat masks --chunk chunk_01
```

## App / viewer exports (HUD strip) and the extra stages

Clips shared from the Tesla app or a viewer are low-res re-encodes with a burned-in
indicator strip (gear, blinkers, speed, autopilot). The pipeline uses that strip:

| Stage | What it does | Where to look |
|---|---|---|
| `hudsync` (menu `H`, also auto-run by `sync`) | Fits per-camera offsets from every speed-digit change and blinker edge seen in all cameras (`hud_sync.py`). ~20 ms accuracy on the test clip. | `work/00_ingest/sync.json`, `hud_sync_check.png` |
| `align` with `mapper: global` | COLMAP global mapper, re-triangulation, then **HUD-speed scale repair** (`metric_fix.py`): the speed read-out gives the true metric length of every step, which fixes segments of straight forward driving that global SfM mis-scales, and gives metric scale. | `03_sparse/0/metric.json` |
| `remask` (menu `R`, after align) | `dyn_mask.py`: keeps **parked** vehicles in the scene and masks only **moving** ones. Each detection's ground point is placed with the solved cameras; tracks that stay put are parked. Per-clip calls go in `02_masks/vehicle_overrides.json` (e.g. a car that waits, then pulls out behind you). Review sheet: `02_masks/vehicle_tracks.jpg`. Re-run `dense` afterwards. | `work/chunk_XX/02_masks/` |
| `print` (menu `P`) | `printable.py`: street corridor → closed colored heightfield solid. Writes `print.obj` (vertex colors), `print.ply`, `print.3mf` (materials colorgroup; `palette: 4` quantises for an AMS) and `environment_m.ply` (metres, for rendering). | `work/chunk_XX/08_print/` |
| `clean` (menu `E`) | Browser editor over the print's top view: paint **delete** / **flatten** / **keep**, then *Save & rebuild*. | `08_print/edits.png` |
| `envmap.py` | Per-frame 360 maps stitched from the six posed cameras + the car path (full camera orientation), for lighting/reflections. | `work/chunk_XX/09_env/` |
| `anim` (menu `M`) | `blender_anim.py` + `plate_comp.py`: **matchmove**. The Blender camera follows the solved front-camera pose over the real video; a car drives `lead_m` ahead on the solved path, lit by our headlights and reflecting the 360 map captured where it is (baked street reflections); the street mesh is a shadow catcher. Set `anim.car_model` to a licensed Model Y model; otherwise a placeholder with Model Y size. | `work/chunk_XX/10_anim/animation.mp4` |
| `dense` | Now uses `dense_prep.py`: every camera becomes exact pinhole views from the solved lens model; the 180 deg rear fisheye is split into three ~75 deg views, so all six cameras go into OpenMVS. Masked pixels (car, HUD) are blacked out first. | `04_dense/`, `05_mesh/scene_textured.obj` |

Things learned on the 2026-11-28 export (see `cameras.yaml`):
- Its camera **labels were rotated 180 degrees** (`-front` was the rear fisheye, pillars and repeaters swapped, left/right swapped). `relabel:` fixes that; remove it for USB originals.
- Self-calibrated intrinsics drifted on dark low-res frames, so `intrinsics:` pins them with mirror pairs sharing values. Delete the block for new footage and re-estimate.
- Ego-car masks for this export are painted in `masks/ego/*.png` (rear bumper/fisheye corners, body edge on the repeaters, 12 px padding column).
- Lenses: published HW4 equidistant FOVs (dashsplat; ISPRS 3D-ARCH 2026) beat self-calibration. The global mapper drifted rig translations, so align runs a second pass with solved rotations + measured positions (`rig_fix.py`).
- The rear camera is lit red by our own tail lights: features use its green channel + CLAHE (`colmap.feature_preprocess`), colours get a constant white balance (`mesh.white_balance`).

## Which cameras does a 2026 Model Y actually record?

The car has more cameras than TeslaCam writes. A 2026 Model Y (HW4 / AI4, including Juniper) has windshield cameras, a front bumper / fascia camera, fender repeaters, B-pillar cameras, a rear camera and a cabin camera. **Dashcam and Sentry save six exterior views:** `front`, `back`, `left_repeater`, `right_repeater`, `left_pillar`, `right_pillar` (pillar cams since software 2025.14 on HW4). The [owner’s manual](https://www.tesla.com/ownersmanual/modely/en_us/GUID-F311BBCA-2532-4D04-B88C-DBA784ADEE21.html) and owner reports agree that the **cabin camera and the front bumper camera are not in the USB clips**. The pipeline will detect those names if you ever add the files yourself, but they are **excluded from reconstruction by default**.

## Are the cameras in sync? What the editor is for

They are close, but not identical frame-for-frame.

- TeslaCam clips are **not always constant frame rate**. Sync players such as [teslareplay](https://github.com/martyearthy/teslareplay) read each file’s MP4 `stts` times instead of assuming 30 fps. Per-frame timestamps can be unreliable if you just count frames.
- A measured HW4 example (Ryan Vogel / [dashsplat](https://github.com/R44VC0RP/dashsplat), reported in [this write-up](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)) found the six cameras **up to 8.7 ms** apart — less than one frame at 30–36 fps. That is the typical scale to expect.
- A slow USB drive can **drop frames**, which looks like a much larger error. Different cameras in the same minute can also have different frame counts and SEI telemetry gaps ([conscientsystems/teslacam](https://github.com/conscientsystems/teslacam) notes a front clip with 2206 telemetry samples and a back clip with 1830).
- Official SEI telemetry (speed, GPS, `frame_seq_no`) exists from firmware **2025.44.25** on HW3+, via [teslamotors/dashcam](https://github.com/teslamotors/dashcam), but may be missing when parked, and official tools still struggle with some HW4 **H.265** clips.

The editor’s auto-assist cross-correlates **motion energy** (TeslaCam has no audio) and is only a starting guess. Always check by eye. Offsets are stored in `sync.json` as “add this many milliseconds to this camera so it lines up with the front camera.”

## Does COLMAP need a calibration board?

Usually no. Once the videos are time-aligned, COLMAP’s [rig support](https://colmap.github.io/rigs.html) is enough:

1. Same filename for the same moment in every camera folder (`front/000001.jpg`, `back/000001.jpg`, …).
2. A `rig_config.json` that says which folders belong to one rigid rig, with one reference camera (`front`).
3. Relative camera poses (`cam_from_rig_*`) are **optional**. If you omit them, COLMAP can estimate them from the synchronized frames. This repo ships an **approximate Model Y template** (metres, X forward, Y left, Z up) in `cameras.yaml`. It is **not factory calibration** — Tesla does not put extrinsics or a camera matrix in TeslaCam / SEI. Bundle adjustment (`ba_refine_sensor_from_rig`) is expected to move those numbers.

A checkerboard is only useful if you want a proper lab calibration. Forward-only highway driving with little side overlap is a more common failure mode than a missing pattern. Use a slower neighborhood clip first.

## Time estimates (rough)

These are **rough estimates, not benchmarks**. Treat them as ±50%, on an RTX 5070 Ti laptop (12 GB), 32 GB of RAM, at the defaults (2 fps, 1280-wide, 1-minute chunks).

| Work | Splat only (default) | Plus dense textured mesh |
|------|----------------------|---------------------------|
| One 1-minute chunk, end to end | about **1–2 hours** | about **2–4 hours** |
| A 10-minute drive (≈10 chunks) | about **8–15 hours** | about **20–35 hours** |

Stage-by-stage, per 1-minute chunk (6 cameras):

1. **FFmpeg extract** — a few minutes. GPU decoder or CPU. Never the bottleneck.
2. **YOLO masks** — a few minutes on GPU. Adding SAM 2 would add much more; leave it off.
3. **COLMAP** — often 20–60 minutes. GPU SIFT if the official Windows CUDA build runs on Blackwell; otherwise CPU SIFT is slower (possibly 1–3 hours). Matching and mapping are mostly CPU. This is the stage most likely to **fail to converge** on highway footage.
4. **Dense mesh** — the slow one: often 1–3 hours per chunk at reduced resolution, and 32 GB of RAM can still get tight. Skip it unless you need a textured OBJ.
5. **Splat training** — about 20–60 minutes on the GPU, no useful CPU fallback. Defaults cap Gaussians at 4 million and stay at half-res. Do not use splatfacto-big on 12 GB.
6. **Preview / export / replay** — seconds to a minute. Replay is real-time in Chrome, not an offline render.

Start with **one** 1-minute chunk overnight-test first, then run the rest overnight.

## GPU vs CPU

| Step | GPU? | Fallback |
|------|------|----------|
| FFmpeg | optional (NVDEC) | CPU decode |
| YOLO masks | preferred | CPU, slower but fine |
| COLMAP SIFT / matching | preferred | `--use_gpu auto` retries on CPU if Blackwell kernels are missing |
| COLMAP mapping | CPU | — |
| OpenMVS dense/mesh | the CUDA build may help; the default download is the CPU zip (safer on sm_120) | CPU, slower |
| Splat training | **required** | none |
| Replay in Chrome | the laptop GPU | — |

## What may still go wrong on Windows

- **PyTorch / gsplat / Nerfstudio on RTX 5070 Ti:** you must use `cu128` wheels. Nerfstudio and gsplat may still need a local CUDA compile (Visual Studio Build Tools + CUDA 12.8 toolkit). That is why **Brush** is the default trainer — it is a single Windows zip and uses WebGPU, not a custom PyTorch extension.
- Official **COLMAP CUDA** zips may not include `sm_120` kernels; the pipeline retries on CPU. Windows Defender may warn because the official binaries are unsigned.
- **Postshot** is the nicest Windows GUI/CLI and imports COLMAP, but it is proprietary and you install it yourself from [jawset.com](https://www.jawset.com/).
- **SAM 2** on native Windows is painful; YOLO-seg is the default.
- **HEVC / H.265** TeslaCam files need a full FFmpeg (Gyan). The sync editor transcodes short H.264 proxies because Chrome often cannot play HEVC.
- **EncryptedClips**, long paths, and forward-motion COLMAP failures are caught with an error message rather than a silent mess.
- Cabin / bumper cameras will not appear unless you add the files yourself.

## Replay viewer

Menu 11 serves `08_replay/` with a tiny local HTTP server (so `file://` CORS does not block the splat). The page uses [Three.js](https://threejs.org/) and [Spark](https://sparkjs.dev/) (MIT) — the same family of viewer used by open-tesla-reality-view and dashsplat — to composite a splat with ordinary meshes.

- A **procedural dark-gray crossover** stands in for a Model Y (not an official Tesla model). Drop a `car.glb` in `08_replay/` to replace it; use a CC0 / CC-BY vehicle mesh, not a trademarked asset.
- The car follows `trajectory.json` (exported from COLMAP’s front-camera poses) with **play / pause / scrub / speed**, a growing **blue trail**, and follow-cam or free-fly.
- **Reflections:** the car uses a PMREM environment from Three’s `RoomEnvironment`. Gaussian splats usually **do not render into a CubeCamera**, so you should not expect a live, perfect reflection of the splat on the body. A baked panorama would be a later improvement.
- On a 5070 Ti in Chrome, a few million splats should be interactive; 4–5 million can drop the frame rate. If it stutters, train a smaller splat.

This idea follows open-tesla-reality-view and dashsplat (chase camera, car in the scene, path visualization). Those projects are referenced, not copied.

## Pushing this to GitHub

This machine cannot create a GitHub repository. After you create an empty repo (for example `eried-bots/tesla-splat`):

```powershell
cd C:\ts\tesla-splat
git init
git add .
git status   # input videos, work/, tools/ binaries should stay untracked
git commit -m "Initial tesla-splat pipeline"
git branch -M main
git remote add origin https://github.com/eried-bots/tesla-splat.git
git push -u origin main
```

A **suggested** MIT license is in `LICENSE`. Change it if you prefer something else. Some **dependencies** are stricter than MIT — see below — and remain under their own terms.

`.gitignore` already excludes `input/` footage, `work/` outputs, `tools/` binaries, and `.venv/`.

## Credits and related work

### Inspirations (TeslaCam → 3D)

- [open-tesla-reality-view](https://github.com/jchacker5/open-tesla-reality-view) — TeslaCam ingest, rig-aware COLMAP, YOLO masks, Brush splats, chase-cam replay. Built for Apple silicon; Windows is untested there. **Inspiration.**
- [dashsplat](https://github.com/R44VC0RP/dashsplat) — HW4 Model 3 prototype: calibration (including clock offset), splats, road atlas, tracked vehicles, chase view. One-drive hobby project. **Inspiration.**

### Academic / open driving-scene reconstruction (usually Waymo or nuScenes, not TeslaCam)

- [Street Gaussians](https://github.com/zju3dv/street_gaussians) (ECCV 2024)
- [DrivingGaussian](https://github.com/VDIGPKU/DrivingGaussian) (CVPR 2024)
- [OmniRe / DriveStudio](https://github.com/ziyc/drivestudio) (ICLR 2025)
- [EmerNeRF](https://emernerf.github.io/) ([code](https://github.com/NVlabs/EmerNeRF))
- [HUGS](https://github.com/hyzhou404/HUGS)
- [S3Gaussian](https://github.com/nnanhuang/S3Gaussian/)
- [Block-NeRF](https://waymo.com/research/block-nerf/)
- [StreetSurf](https://ventusff.github.io/streetsurf_web/)
- [UniSim](https://waabi.ai/research/unisim)

Tesla’s own occupancy networks and world simulator are closed; public talks: [AI Day 2021](https://www.youtube.com/watch?v=j0z4FweCy4M), [CVPR WAD 2023](https://www.youtube.com/watch?v=6x-Xb_uT7ts), [ICCV 2025](https://www.youtube.com/watch?v=IRu-cPkpiFk).

### Dependencies (this repo calls them)

| Tool | Role | License notes |
|------|------|----------------|
| [FFmpeg](https://ffmpeg.org/) | Extract / transcode | LGPL/GPL depending on build (Gyan’s Windows build is typically GPL) |
| [COLMAP](https://colmap.github.io/) 4.x | Rig-aware SfM | BSD |
| [Brush](https://github.com/ArthurBrussee/brush) | Default splat trainer | Check the repo; convenient Windows zip, no CUDA compile |
| [OpenMVS](https://github.com/cdcseacave/openMVS) | Optional dense mesh + texture | AGPL-3.0 — if you enable the mesh stage, AGPL terms may apply to that combination |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | Default mover masks | **AGPL-3.0** unless you have a commercial license |
| [Spark](https://sparkjs.dev/) + [Three.js](https://threejs.org/) | Replay viewer | MIT |
| [Postshot](https://www.jawset.com/) | Optional splat backend | **Proprietary** |
| [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) + [gsplat](https://github.com/nerfstudio-project/gsplat) + [splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) | Optional splat backend | Apache-2.0 / related; installing on Windows + sm_120 can be hard |

Related tools you may use by hand: [INRIA 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) (**non-commercial** research license — not the default here), [Instant-NGP](https://github.com/NVlabs/instant-ngp), [Meshroom](https://github.com/alicevision/Meshroom), [OpenMVG](https://github.com/openMVG/openMVG), [RealityScan](https://www.realityscan.com/) (proprietary), [SuperSplat](https://superspl.at/editor).

### Masking / robust reconstruction (referenced, not required)

[SAM 2](https://github.com/facebookresearch/sam2), [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [SpotLessSplats](https://github.com/lilygoli/SpotLessSplats), [WildGaussians](https://github.com/jkulhanek/wild-gaussians/).

### TeslaCam viewers and metadata

[teslamotors/dashcam](https://github.com/teslamotors/dashcam) and the [SEI Explorer](https://teslamotors.github.io/dashcam/sei_explorer.html), [teslareplay](https://github.com/martyearthy/teslareplay), [tesla_dashcam](https://github.com/ehendrix23/tesla_dashcam).

## Online viewer (GitHub Pages)

`docs/` is a static site: an orbitable 3D view of the reconstructed street (dense
point cloud in metres, driven path, the Model Y at true scale; *Drive* moves it
along the path), plus the animation and the printable 3MF.

Rebuild it after a new run, then commit `docs/`:

```text
.venv\Scripts\python explore.py work\chunk_01 --site docs --no-serve
```

Enable it once in the repository settings: **Settings → Pages → Build from a
branch → `main` / `/docs`**. The site is then at
`https://<user>.github.io/<repo>/`. Locally: `Run.bat explore`.

### v2: Gaussian splats (`docs/v2/`)

A second viewer where the scene is a Gaussian splat instead of points + mesh
(`splat_train.py`, gsplat on CUDA, rendered with [Spark](https://sparkjs.dev)):

- trained in the viewer's metric frame from the undistorted front + pillar views
  (the rear and repeater views disagree too much at night and blur everything);
- started from the dense cloud plus the textured ground mesh (night asphalt has
  almost no stereo points, so the road is seeded from it);
- **ground depth supervision**: each view gets a coarse depth map of the ground
  (ray-marched heightfield, occluders from the dense cloud left out) and an
  anti-needle penalty, so the road does not turn into ray-aligned streaks when
  seen from off the driven line;
- exported as SPZ (gzip, SH degree 1, ~15 bytes per splat): desktop gets every
  splat, phones the first 1M by importance.

`objects.py` (detect road users with YOLO11-seg and place them in 3D) is an
experiment that is not used by the viewer.

```text
# Windows: gsplat compiles its CUDA kernels on first use; run in a VS x64 prompt
python splat_train.py work_car\chunk_01 --steps 60000 --max-w 2000 --cap 3500000 --cams front,left_pillar,right_pillar --depth-weight 0.15 --mvs-depth
python explore.py work_car\chunk_01 --site docs --v2 --no-serve
```

### v3: occupancy, Tesla-display style (`docs/v3/`)

A third, different approach (`occ_v3.py`, notes in `research/v3_research.md`): no
photogrammetry or splat training, but per-frame learned perception fused into a
20 cm voxel grid, drawn like the in-car FSD visualization:

- metric depth per view with Depth Anything V2 Metric Outdoor (on gamma-lifted
  night frames), scale fitted robustly per view against the road heightfield,
  the OpenMVS depth maps and the dense cloud, smoothed per camera;
- semantics per view with Mask2Former (Mapillary Vistas): road, lane marking,
  snow/terrain, vegetation, poles, buildings, vehicles, people;
- log-odds occupancy with free-space carving and a class vote; ground classes
  collapse to a smooth height map, everything else stays raw voxels, so the
  crashed cars appear as observed occupancy, not as placed models;
- `occ.bin` (10 bytes per voxel, importance-sorted so phones load a prefix),
  `occ.json`, `lanes.json`; the viewer renders it as one instanced mesh with
  FSD / Photo / Classes looks.

```text
python occ_v3.py work_car\chunk_01 --voxel 0.2
```

#### Any minute, no COLMAP (`occ_minute.py`, `docs/m/`)

The same occupancy for every decrypted TeslaCam minute in minutes instead of hours:

- poses from the car's own SEI telemetry (speed integrated along the compass heading);
  camera sync from the ~10 Hz telemetry update ticks (pillars +1, repeaters −1 frame);
- the rig in `rig_car.json` (solved chunk_01 rotations in the vehicle frame, measured
  positions, published lenses); fisheye views are resampled to pinhole;
- depth / semantics / fusion from `occ_v3.py`; depth scale per view from the road plane
  under the known camera height; road grade from the front camera's road heights;
- fused in ~100 m segments along the drive; output `docs/m/<eN_mM>/` (event / minute
  index; the clip-name mapping stays in the git-ignored `work_min/names.json`).

```text
python occ_minute.py input\from_car\decrypted 2026-11-27_19-46-25   # one minute
python occ_minute.py --all input\from_car\decrypted                  # all new minutes + docs/m/index.html
python occ_minute.py --build-rig work_car\chunk_01                   # only to rebuild rig_car.json
```

### v4: generated chase camera (`docs/v4/`)

A toy version of the "Reality View" idea (Tesla FSD v15; a community clone on Reddit used
Conditional MeanFlow): a generative model paints a third-person view from the six real
cameras, the virtual camera pose and its own previous frame. Nothing is rendered from 3D at
view time.

- `v4_data.py`: renders v2 splat views from random chase poses around the car (yaw ±70°,
  height 1.8–10 m) as targets, encodes them with the SD VAE (`sd-vae-ft-mse`, 512×288 →
  4×36×64), and stores DINOv2-small tokens of the six cameras (96 per camera).
- `v4_train.py`: an 81M-parameter DiT (adaLN pose, cross-attention to camera tokens,
  previous latent concatenated) trained with MeanFlow (arXiv 2505.13447; du/dt by finite
  differences so fused attention works). About 4.6 h for 25k steps at batch 24 on a
  12 GB GPU.
- `v4_record.py`: samples every frame × 18 views (9 yaws × chase/high) with 2 steps and
  feedback, writing 3×3 grid videos; the browser crossfades tiles and draws the car on top.

`tools\v4env.bat` (git-ignored) is just the VS x64 environment plus a Python with gsplat,
diffusers and transformers (`DINOv2` via `AutoModel`).

```text
tools\v4env.bat v4_data.py   work_car\chunk_01
tools\v4env.bat v4_train.py  work_car\chunk_01 --steps 25000 --batch 24 --bf16
tools\v4env.bat v4_record.py work_car\chunk_01 --site docs
```

Results on the crash clip (PSNR against the splat target): chase grid 22.7 dB, high grid
20.4 dB. Camera test: all cameras 23.7 dB, front camera off 23.8 dB, all off 21.1 dB.
Views are soft and smeared; the model only knows this one street.

**Full minute (`docs/minute/v4/`).** One model trained on both drives (50k steps, about 10 h):

```text
tools\v4env.bat v4_data.py   work_car\chunk_02 --out 15_v4b
tools\v4env.bat v4_train.py  work_car\chunk_01 --data work_car\chunk_01\15_v4,work_car\chunk_02\15_v4b --out 15_v4b --steps 50000 --batch 24 --bf16
tools\v4env.bat v4_record.py work_car\chunk_02 --data 15_v4b --model work_car\chunk_01\15_v4b\model.pt --splat 12_splat --site <site>
```

Minute: chase 23.0 dB, high 19.7 dB; camera test 25.1 / 25.0 / 20.5 dB. The same model
on the crash clip gave chase 22.6, high 18.9, tests 23.8 / 23.6 / 21.3: not better than the
clip-only model, so `docs/v4` keeps the old recording.

## Third-party car model

The animation uses "2025 Tesla Model Y" by **BloxBloger** on Sketchfab
(https://sketchfab.com/3d-models/none-619601e7800d418da5922c4fa7833f74),
licensed **CC BY-NC 4.0**: credit the author, no commercial use. The file is not
in this repository (`models/` is git-ignored); download it yourself to
`models/model_y_2025.glb`. The published site (`docs/car.glb`, `docs/animation.mp4`)
redistributes it non-commercially with this attribution (also in `docs/CREDITS.md`).

## License

Suggested project license: MIT (see `LICENSE`). You can change it before you push. Third-party tools keep their own licenses; AGPL (YOLO, and OpenMVS if you use it) and Postshot’s proprietary terms matter if you distribute builds or enable those stages.
