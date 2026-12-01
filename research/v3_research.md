# v3 research: FSD-style occupancy world from learned depth + segmentation

Date: 2026-12. Scope: per-frame metric depth + semantics, fused into voxels, then shown in a three.js viewer that runs on phones.
Notes: "(verify)" means a secondary source or my own estimate. VRAM figures are rough fp16 numbers at about 518-1024 px input.

## RECOMMENDATIONS (TL;DR)

- RECOMMENDATION: Do not use nuScenes-trained occupancy networks (SurroundOcc, FlashOcc, TPVFormer, OpenOccupancy). Build our own pipeline instead: per-view metric depth, then robust per-frame scale fit to the COLMAP points, then semantic segmentation, then log-odds occupancy fused with ray-cast free-space carving, plus per-voxel class voting.
- RECOMMENDATION (depth, primary): `Ruicheng/moge-2-vitl-normal` (MoGe-2, MIT). It gives metric point maps and normals, takes our known intrinsics, and has clean edges with few flying pixels. Use `depth-anything/DA3METRIC-LARGE` (Apache-2.0) as a second opinion and fallback. Average the two only where they agree.
- RECOMMENDATION (depth, multi-view option): Depth Anything 3 any-view (`depth-anything/DA3-LARGE-1.1`, CC BY-NC, fine for a hobby project) with our COLMAP poses as input. Pose-conditioned DA3 gives depth that is consistent across frames. Try it on one 8-camera time slice before committing to it.
- RECOMMENDATION (segmentation): `facebook/mask2former-swin-large-mapillary-vistas-semantic` (65 classes, including Snow, Curb, Lane Marking, Street Light, Pole, Guard Rail and Car). Fallback: `shi-labs/oneformer_cityscapes_swin_large`. Run it on gamma-lifted frames.
- RECOMMENDATION (fusion): Use probabilistic occupancy (OctoMap-style log-odds) with free-space carving. Do not use TSDF. Voxel size is 0.20 m near the road (|lateral| < 15 m) and 0.40 m beyond. Clamp rays at 35 m, or 20 m for side and rear cameras at night. Keep a voxel when its occupied probability is >= 0.7 and it has at least 3 hits from at least 2 distinct frames.
- RECOMMENDATION (scale): For each frame and camera, fit depth_colmap ≈ s·d_pred with IRLS/Huber in log-depth against the COLMAP sparse points (or v1 OpenMVS dense points) that project into the frame. Smooth `s` over time per camera, and reject frames with fewer than 30 inliers. Add a shift term only for affine-invariant models (fit it in disparity space).
- RECOMMENDATION (viewer): Use a dark Tesla-like palette with near-black fog and a grey road plane. Draw occupancy as greedy-meshed cubes with flat shading, colored by class and lightly by height, and baked into a single glTF (meshopt/Draco). Show the ego Model Y as a white/light-grey matte body. Do NOT swap the crashed cars for car models. Draw them as raw voxels, optionally with a soft blue/amber "attention" tint.

---

## 1. What Tesla's visualization and occupancy network look like

### How it works
- **AI Day 2021 ("vector space")**: all 8 cameras pass through RegNet+BiFPN, then a transformer projects image features into a top-down vector space. This is fused over time with a feature queue and a spatial RNN. The outputs are lanes (a "language of lanes"), objects and road edges. https://analyticsindiamag.com/ai-trends/the-brilliant-language-of-lanes
- **Occupancy network (CVPR 2022 WAD + AI Day 2022)**: one volumetric output from all cameras. Each voxel or continuous 3D point gets an occupancy probability and an occupancy flow (motion). It is semantics-light ("general obstacle detection"), which is how unknown debris is handled. It also outputs surface and road geometry, and works like a generalizing NeRF that can render images differentiably. https://www.engineering.com/tesla-ai-day-2022-tesla-is-not-a-car-company/ , https://www.teslarati.com/tesla-autopilot-enables-car-perceive-space , https://www.tesmanian.com/blogs/tesmanian-blog/tesla-found-a-solution-to-general-obstacle-detection-with-the-use-of-occupancy-networks
- **Resolution**: a hacker dump of the 2021 firmware's voxel BEV output showed a 384×255×12 probability grid at about 0.33 m per voxel, reaching about 100 m ahead. Only static structure appeared (curbs, posts, medians, trees, buildings); moving cars were excluded. The renders kept voxels above a 0.75 threshold (0.5 also tried). https://threadreaderapp.com/thread/1447384328304922631
- **Patent analysis**: default voxel 33 cm, refined to about 10 cm for occupied voxels near the car. The same occupancy data drives the in-car 3D map (verify, secondary source). https://teslahubs.com/blogs/tips/how-tesla-fsd-works-part-5-modeling-a-physical-world-without-lidar

### In-car visualization conventions (FSD Beta 10.x to v12)
Source unless noted: https://www.notateslaapp.com/tesla-reference/636/all-tesla-fsd-visualizations-and-what-they-mean
- **Overall style**: simple, sketch-like and grey-tone. Objects are plain white/grey unless they need attention. Then they turn **blue** (in or entering the ego path), **red** (act now / FCW) or **darker grey** (lead vehicle).
- **Lanes**: vector lines. White solid and dashed lines are white, yellow lines are yellow. **Road edge / drivable boundary is a red line** (thin, slightly glowing on the dark theme). Crosswalks are solid grey bands between two lines. Stop lines turn red near a stop.
- **Planned path**: a continuous blue ribbon. Darker blue means accelerating, faded blue means where the car will stop. Before 10.8 it was a dotted grey/teal line.
- **Unknown objects**: drawn as a generic "debris pile", not in their real shape. Poles are short grey sticks along the edge. Cones are orange.
- **Ultrasonic / occupancy proximity arcs** around the ego car: grey, then yellow, then red as distance shrinks.
- **Camera and theme** (from owner videos, verify): a chase camera behind and above the ego car, looking down about 20-30°, with a wide FOV. When the camera "zooms out" at speed, it rises and pulls back. The ego car is a clean white/light-grey Model 3/Y (paint color on newer UIs) with soft studio lighting. At night the UI uses a near-black/charcoal background where the road surface is a slightly lighter dark grey and blends into fog/darkness about 60-100 m out. There is no skybox and no terrain texture. Tesla reportedly moved toward Unreal Engine and 3D terrain for future visualizations. https://www.notateslaapp.com/news/3008/tesla-to-switch-to-unreal-engine-for-improved-fsd-visualizationsk , https://www.notateslaapp.com/news/728/tesla-to-add-3d-terrain-to-visualizations
- **AI Day occupancy demo look** (verify): colored cubes on black, colored by semantic/height, with the road shown as a flat surface and not as voxels.

### Visual-design spec for three.js (v3 "FSD look", night)
| Element | Spec |
|---|---|
| Background / clear colour | `#0d0f12` (charcoal-black). `scene.fog = new THREE.Fog(0x0d0f12, 40, 140)` |
| Road / ground | Do not voxelize. Fit a smooth height-field mesh from road and snow voxels (or reuse the v1 ground mesh geometry). Colour `#2a2d33` road, `#3a3e46` snow shoulder. Use MeshLambert or MeshStandard with roughness 1 and no texture |
| Lane lines | From seg class "Lane Marking" projected to the road: ribbons 0.12-0.15 m wide, offset 1 cm above the road, `#e8e8e8` with opacity 0.85, solid or dashed as observed. Draw yellow `#e6c34a` only if seen. On a snowy rural road there may be none, so fall back to road edges only |
| Road edge / curb | Polyline along the road-to-snow or curb boundary. `#d6423a` red, 0.08 m, emissive, slight bloom optional (skip bloom on phones) |
| Occupancy voxels | Greedy-meshed boxes with flat normals, `MeshLambertMaterial({vertexColors:true})`. Shading = class colour × (0.75 + 0.25·height/3 m). Draw a 1 px darker edge via a baked vertex AO term, not a line pass. Palette: vegetation/trees `#6f8f7a`, poles/street lights `#b9c0c8` (lamp head with emissive `#ffd9a0` glow sprite), guard rail `#9aa3ad`, buildings `#8a8f99`, vehicles (crashed cars) `#cfd6de` (or "attention" `#4a90e2`), unknown/other `#a7a7a7`, snow banks `#e6ebf0` at 50% brightness |
| Free space hint (optional) | Faint drivable-area tint `#33415a` at 25% on the road around the ego car |
| Ego car | v1/v2 Model Y mesh, matte white `#e9ecef`, roughness 0.5, a small hemisphere light, a soft blob shadow decal. Planned "path" = blue ribbon `#3e7bfa` → `#3e7bfa00` along the real trajectory ahead |
| Lights | `HemisphereLight(0xbfd4ff, 0x101215, 0.6)` + one directional light (key from above-front). No real-time shadows |
| Camera | Default chase cam 7 m behind and 3.5 m up, 25° down, FOV 60. Lerp the follow. Optional top-down and Ride views as in v2 |
| Performance | One merged mesh per class chunk (50 m tiles), under about 300k triangles total. glTF + `EXT_meshopt_compression`. Avoid one InstancedMesh per frame |

---

## 2. Open-source occupancy work: what is usable on our footage

| Repo | What it is | Usable for us? |
|---|---|---|
| Occ3D https://arxiv.org/abs/2304.14365 (github.com/Tsinghua-MARS-Lab/Occ3D) | Benchmark and label pipeline (nuScenes/Waymo, 0.4 m, 200×200×16) | Its **label pipeline** idea is useful: multi-frame aggregation, ray-casting visibility masks, removing unobserved voxels. Its models and labels are not |
| SurroundOcc https://arxiv.org/abs/2303.09551 (github.com/weiyithu/SurroundOcc) | 6-camera 2D→3D attention trained on LiDAR-derived dense labels | No. Trained on nuScenes 6-pinhole rigs, mmdet3d/mmcv-1.x on Linux/CUDA 11, large domain gap (Tesla rig, night, snow) |
| OpenOccupancy (github.com/JeffWang987/OpenOccupancy), TPVFormer (github.com/wzzheng/TPVFormer) | nuScenes occupancy baselines and tri-plane features | Same problem: rig-specific checkpoints, no zero-shot transfer. UniOcc notes even nuScenes→Waymo fails https://arxiv.org/abs/2503.24381 |
| FlashOcc https://arxiv.org/abs/2311.12058 (github.com/Yzichen/FlashOCC) | Fast BEV→3D channel-to-height | Deployment-oriented, same nuScenes dependence |
| SelfOcc (github.com/huang-yh/SelfOcc), OccNeRF (github.com/LinShan-Bin/OccNeRF), GaussianOcc (github.com/GANWANSHUI/GaussianOcc), RenderOcc | Self-supervised occupancy trained by rendering video frames | They need training on hours of rig data. On a single short clip this becomes per-scene optimization, which v2 already does better |
| GS-Occ3D https://arxiv.org/html/2507.19451v3 | Vision-only occupancy **labels** from splat reconstructions | **Relevant idea**: voxelize our v2 Gaussians (opacity-weighted) as an extra evidence source for fusion |

Conclusion: the realistic route is classic geometric fusion of foundation-model depth with our known poses (Occ3D-style labelling done by us). Optionally add v2 splat centres as extra "hit" evidence.

---

## 3. Models

### 3a. Monocular / multi-view metric depth (all pip-installable and run on Windows with torch cu128)
| Model | HF id | Licence | Metric? | VRAM (est.) | Notes for night/snow |
|---|---|---|---|---|---|
| **MoGe-2** ViT-L | `Ruicheng/moge-2-vitl-normal` (also `-vitb-normal`, `-vits-normal`) | MIT (code + weights, verify card) | Yes, point map + normals. Accepts a known FOV | ~3-4 GB | Sharpest geometry and edges. Normals help separate road from vertical obstacles. `pip install git+https://github.com/microsoft/MoGe` https://github.com/microsoft/moge , https://arxiv.org/abs/2507.02546 |
| **Depth Anything 3** metric | `depth-anything/DA3METRIC-LARGE` (0.35B) | Apache-2.0 | Yes: `metric = focal_px * out / 300` | ~3-4 GB | Newest DINOv2 data scale. Mono model https://github.com/ByteDance-Seed/Depth-Anything-3 |
| DA3 any-view | `depth-anything/DA3-LARGE-1.1`, `DA3-GIANT-1.1`, `DA3NESTED-GIANT-LARGE-1.1` (metric, 1.4B) | CC BY-NC 4.0 (BASE/SMALL Apache) | Nested = metres | Large ~5 GB. Giant tight on 12 GB; use DA3-Streaming (<12 GB) | **Accepts camera poses** for multi-view-consistent depth. Most promising for cross-camera consistency |
| Depth Anything V2 metric outdoor | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` (transformers ≥4.45) | card says Apache-2.0 (verify, the V2-Large relative model is CC BY-NC) | Yes, VKITTI fine-tune, max 80 m | ~2-3 GB | Easy `pipeline("depth-estimation")`. Metric scale biased to KITTI-like cameras https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf |
| UniDepth v2 | `lpiccinelli/unidepth-v2-vitl14` | CC BY-NC 4.0 | Yes, also predicts intrinsics | ~5-6 GB | Best zero-shot driving numbers in some studies. Repo install is fussier (xformers) https://github.com/lpiccinelli-eth/UniDepth |
| Metric3D v2 | torch.hub `yvanyin/metric3d` `metric3d_vit_large/giant2`, weights `JUGGHM/Metric3D`, ONNX `onnx-community/metric3d-vit-large` | BSD-2 | Yes, needs focal (canonical camera) | L ~4 GB, giant2 ~8-10 GB | Strong on driving data (KITTI/nuScenes). Good second opinion https://github.com/YvanYin/Metric3D |
| VGGT | `facebook/VGGT-1B` (CC BY-NC), `facebook/VGGT-1B-Commercial` (gated) | NC / custom | Up to scale (normalise to ours) | ~8 GB for a few frames | Multi-view feed-forward. We already have poses, so it adds little https://huggingface.co/facebook/VGGT-1B-Commercial |
| MASt3R / DUSt3R | `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` | CC BY-NC-SA | Roughly metric | ~6-8 GB pairs | Pairwise. Superseded by VGGT/DA3 for our use |

**Night reality check.** All of these were trained mostly on daylight images. DepthDark reports clear DA-V2 degradation on nuScenes-Night and RobotCar-Night https://arxiv.org/html/2507.18243v1 . Depth Anything AC targets adverse conditions (`ghost233lism/DepthAnything-AC`, ViT-S only, CC BY-NC) https://arxiv.org/abs/2507.01634 . A zero-shot weather study found UniDepth > Depth Anything on DrivingStereo, with neither robust https://isprs-annals.copernicus.org/articles/XI-2-2026/473/2026/ . Mitigations for our footage:
1. Pre-process by applying gamma/CLAHE to the luminance before inference. Feed the same image to depth and seg.
2. Mask out sky (seg), ego body and hood, and lens-flare blooms around street lights (luminance > 0.97 dilated by 15 px). Also mask very dark pixels (luma < 0.04): their depth is hallucinated.
3. Trust depth only where the per-frame scale fit to COLMAP points has many inliers. Cap range at 25-35 m: headlights reach about 50 m and street lights cover only pools of light.
4. Agreement test: keep pixels where MoGe-2 and DA3 (after scale fit) differ by under 10%. Many frames from 8 cameras give enough redundancy.
5. Drop "flying pixels" where |∇log d| is above a threshold, then erode the mask by 2 px.

### 3b. Semantic segmentation (HF transformers)
| Model | HF id | Classes | Notes |
|---|---|---|---|
| **Mask2Former Swin-L Mapillary Vistas** | `facebook/mask2former-swin-large-mapillary-vistas-semantic` | 65, including Snow, Terrain, Curb, Lane Marking (general and crosswalk), Street Light, Pole, Utility Pole, Guard Rail, Car, Sky | Best class set for us (snow, lamp heads, lane marks). ~4-6 GB at 1024 px. Licence "other" (Vistas data is NC) https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic |
| Mask2Former Swin-L Cityscapes | `facebook/mask2former-swin-large-cityscapes-semantic` | 19 | Robust and standard. No snow or lane-marking class |
| OneFormer Cityscapes | `shi-labs/oneformer_cityscapes_swin_large` (also `_dinat_large`) | 19 | Similar quality, uses a task token |
| SegFormer B5 | `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` | 19 | Light (~2 GB), fast fallback |
Usage: `AutoImageProcessor` + `Mask2FormerForUniversalSegmentation`, then `post_process_semantic_segmentation(out, target_sizes=[(H,W)])`. Store per-pixel softmax top-1 and its confidence. Discard predictions with confidence < 0.5. Night errors average out through 3D voting.

Class mapping for the viewer: road/lane/crosswalk/manhole → ROAD (goes into the ground height-field). Snow/terrain/sidewalk → SHOULDER (ground). Curb → EDGE. Car/truck/etc → VEHICLE (raw voxels, no model swap). Pole/street light/traffic sign → POLE. Vegetation → VEG. Building/wall/fence/guard rail → STRUCTURE. Everything else non-sky → UNKNOWN (grey "debris" voxels, Tesla-like).

---

## 4. Fusion

### Method choice
- **TSDF** (Open3D `ScalableTSDFVolume`, VoxelBlockGrid on GPU) assumes consistent surface depths. Inconsistent, noisy monocular depth across frames smears into double surfaces, and its marching-cubes output is a mesh, not voxels. It is good for the road height-field only.
- **Voting / hit counting only** keeps all the noise from single bad frames (ghost walls at depth errors).
- **Probabilistic occupancy with free-space carving** (OctoMap: log-odds hit `+0.85`, miss `-0.4`, clamp [-2, 3.5]) is the best fit. Bad depth from one frame gets carved away by other views whose rays pass through it. "Unknown vs free vs occupied" maps directly onto Tesla's representation and Occ3D visibility masks. https://octomap.github.io/ , Occ3D ray-casting visibility in https://arxiv.org/abs/2304.14365
- Implementation: a custom torch CUDA kernel or vectorised DDA over sparse hashed voxels (dict of int64 keys → (logodds, class histogram[K], hits, frame_bitset)). Subsample rays (every 4th pixel at about 960 px width is enough). Free-space updates stop 1 voxel before the hit, and miss weight is down-weighted for rays longer than 20 m. Alternatives: `open3d.t.geometry.VoxelBlockGrid` (TSDF + labels) or `nvblox` (Linux-centric, skip on Windows).
- Semantics: per-voxel class histogram weighted by seg confidence × depth confidence. Final label is the argmax, with ties going to UNKNOWN.
- Post-processing: remove isolated components under 4 voxels. Fill 1-voxel holes vertically for poles and trees. Drop voxels unobserved by at least 2 frames. Compute ground as the per-column lowest ROAD/SHOULDER surface, smooth it (bilateral filter on a 0.2 m grid) and export it as a mesh. Only voxels more than 0.15 m above ground get exported as cubes (Tesla-style: the road is a surface, obstacles are voxels).

### Voxel size
Tesla uses 0.33 m with a 0.10 m refinement near the car, and Occ3D uses 0.4 m. For our phone viewer and depth noise (several % of range): **0.20 m within about 15 m laterally of the trajectory, 0.40 m out to 40 m**. That is roughly 1-3 M sparse voxels before culling and about 100-300k after (fine after greedy meshing). The crashed cars sit about 5-10 m off the road, so they fall in the 0.20 m zone (a car ≈ 22×9×7 voxels).

### Scale alignment to our metric reconstruction
We have COLMAP poses, intrinsics, sparse points (scaled to metric via HUD speed and rig) and optionally v1 OpenMVS dense points.
1. For each (frame, camera), project the reconstruction points with a z-buffer (dense v1 points: keep the nearest per 4×4 px cell). Keep points whose 3D track was seen in this image (sparse) or that pass the z-buffer (dense).
2. Model: metric models use `z_ref = s · z_pred` (1 DoF). For affine-invariant relative models (DA-V2 relative, DA3 mono), fit `1/z_ref = a · disp_pred + b` and invert.
3. Robust fit: first take the median of log(z_ref/z_pred) as the initial value, then IRLS with Huber (δ = 0.05 in log space) or RANSAC with a 2-point sample for the affine case. Use only points with 2 m < z < 35 m that are not masked (sky, glare, dark).
4. Quality gate: at least 30 inliers and residual MAD < 0.08, otherwise interpolate `s` from neighbouring frames of the same camera. Then smooth log s over time per camera (median of 5, then Gaussian σ = 3 frames). For metric models, `s` should stay near 1; a large drift flags a broken frame.
5. Optional refinement: per-frame low-order scale field `s(u,v)` (bilinear 3×3 grid) to fix the near/far tilt typical of night depth. Regularise it toward the global `s`.
6. Validation: reproject the fused voxels into held-out frames and check the seg/edge alignment. Also measure Chamfer distance between the fused surface and the v1 dense cloud over areas they share.

### Suggested pipeline (scripts)
`v3_depth.py` (MoGe-2 + DA3METRIC, save fp16 npz plus confidence) → `v3_seg.py` (Mask2Former Vistas) → `v3_scale.py` (per-frame s, plots) → `v3_fuse.py` (log-odds carving + class voting, sparse hash on GPU) → `v3_export.py` (ground height-field mesh, greedy-meshed class chunks, lane/edge polylines, glTF+meshopt) → `docs/v3/index.html` (three.js, spec above).
