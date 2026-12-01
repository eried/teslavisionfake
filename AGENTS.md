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
- `docs/m/<name>/`: fast v3 occupancy for any minute, built with
  `python occ_minute.py --all input/from_car/decrypted`. No COLMAP; poses come from
  telemetry.
- The source pages are `web/*/index.html`. Copy them into `docs/` after editing.

## State (2026-12-01)
- `docs/minute` v1 is built. v2 is training: 40k steps, cap 2.2M, 1400 px.
  A 3.5M / 1800 px run overflowed the 12 GB of VRAM and diverged.
  After training: `explore.py work_car/chunk_02 --site docs/minute --v2 --no-serve`,
  then `occ_v3.py work_car/chunk_02 --voxel 0.2 --site docs/minute`, then copy
  `web/v3/index.html` to `docs/minute/v3/`.
- More minutes need the owner to decrypt them at dashcam.tesla.com (their login).
  Then run `occ_minute.py --all`.
- Known v3 issues: the two ditch cars merge into one blob; lane z sits about 0.4 m low;
  the left pillar is the weakest camera; the chunk_02 MVS cloud is sparse (357k points).
  Optional improvement: densify with OpenMVS.
