# Notes for agents

See README.md for the pipeline. This file holds the rules and the current state.

## Hard rules
- Never commit sources: videos, decrypted clips, `*.telemetry.json`, anything under
  `input/`, `work*/` or `logs/`. They hold GPS, timestamps and place names.
- Nothing under `docs/` may contain latitude/longitude, clip date-times or place names.
  Name minutes neutrally (`e1_m11`). The name map lives in `work_min/names.json`,
  which is git-ignored.
- GitHub limit: 100 MB per file. Keep anything in `docs/` under about 50 MB.
- The car model is CC BY-NC; keep its credit in `car.json` and the viewer.

## Site layout (GitHub Pages from `docs/`)
- `docs/` (v1 cloud/mesh), `docs/v2` (Gaussian splats) and `docs/v3` (occupancy):
  the 19 s crash clip, `work_car/chunk_01`.
- `docs/minute/` (+ `v2/`, `v3/`): the full decrypted minute, `work_car/chunk_02`,
  config `config_car_minute.yaml`.
- `docs/v4/`: generated chase camera (MeanFlow model, recorded offline as grid videos),
  `work_car/chunk_01/15_v4`. Scripts `v4_data.py`, `v4_train.py`, `v4_record.py`.
- `docs/m/<name>/`: fast v3 occupancy for any minute, built with
  `python occ_minute.py --all input/from_car/decrypted`. No COLMAP; poses come from
  telemetry.
- The source pages are `web/*/index.html`. Copy them into `docs/` after editing.

## State (2026-12-10)
- `docs/minute` v1, v2 and v3 are published. v2: 40k steps, 2.0M splats, 1400 px,
  holdout PSNR 27.88. It does not use `--mvs-depth`: chunk_02's COLMAP night depth
  maps (2-13% valid) made training diverge after about 14k steps. Road depth alone
  converges.
- `splat_train.py --norm-max` (default 170 m) caps the normalisation scale. Without
  the cap, long drives take step sizes about 3x too large.
- More minutes need the owner to decrypt them at dashcam.tesla.com (their login).
  Then run `occ_minute.py --all`.
- Known v3 issues: the ditch cars (crash clip, x 76-90 m) are barely there: at night the
  segmentation labels most of them building/person, only ~345 vehicle voxels remain (not a
  clustering problem). Lanes are fine: the viewer drapes them onto the road surface. The left pillar is the weakest camera; the chunk_02 MVS cloud is sparse (357k points).
  Optional improvement: densify with OpenMVS, then retry `--mvs-depth`.
- v4 is published: 25k steps (about 4.6 h, batch 24, bf16), 2-step sampling. PSNR against
  the splat target: chase 22.7 dB, high 20.4 dB; all cameras off 21.1 dB vs 23.7. Views are
  soft. To improve: more steps, more data (other minutes), or a bigger VAE/latent. Render
  cameras in batches of 8 (40 at once takes 18 s and 16 GB); decode the VAE in fp32.
- `docs/minute/v4` is published from one model trained on both drives
  (`work_car/chunk_01/15_v4b/model.pt`, 50k steps): minute chase 23.0 dB, high 19.7 dB, cameras
  off 20.5 vs 25.1 dB. On the clip it was not better (high 18.9 vs 20.4), so `docs/v4` was kept.
  Doubling steps and data did not sharpen the views; the bottleneck is likely the 4×36×64 latent.
- Difix3D+ (`difix_views.py` + `splat_train.py --resume --extra --lr-scale 0.2`, 3 progressive
  rounds on chunk_01, `12_splat_dp_r1..3`) cleans off-path views (less streaking, crisper
  edges) but fades the yellow centre dashes; holdout PSNR 31.49 (control) -> 30.65. Not
  published. A lower `--extra-weight` or masking the road in the Difix loss might keep the lanes.
- `docs/minute/print.3mf` (250 mm) is built from the v2 splats, not the sparse MVS cloud:
  `splat_cloud.py work_car/chunk_02 --topdown 0.1` renders the splats straight down into a
  coloured point cloud (80% of cells observed vs 2% from MVS), then
  `printable.py ... --cloud work_car/chunk_02/12_splat/cloud_world.ply --cell 0.3 --length-mm 250`.
