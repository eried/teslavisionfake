#!/usr/bin/env python3
"""TeslaCam to textured mesh + Gaussian splat pipeline (Windows-first)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LOGGER = logging.getLogger("tesla-splat")

CAMERA_ORDER = (
    "front",
    "back",
    "left_repeater",
    "right_repeater",
    "left_pillar",
    "right_pillar",
)

# Conservative ego-body bands, as fractions of (left, top, right, bottom).
# Replace these with painted PNGs in masks/ego/ when you want a tighter fit.
EGO_BANDS = {
    "front": (0.0, 0.78, 1.0, 1.0),
    "back": (0.15, 0.82, 0.85, 1.0),
    "left_repeater": (0.55, 0.55, 1.0, 1.0),
    "right_repeater": (0.0, 0.55, 0.45, 1.0),
    "left_pillar": (0.0, 0.70, 1.0, 1.0),
    "right_pillar": (0.0, 0.70, 1.0, 1.0),
}

YOLO_CLASS_IDS = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}

TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")
STAGE_DIRS = {
    "ingest": "00_ingest",
    "frames": "01_frames",
    "masks": "02_masks",
    "align": "03_sparse",
    "dense": "04_dense",
    "mesh": "05_mesh",
    "splat": "06_splat",
    "export": "07_export",
}

DEFAULT_CONFIG = ROOT / "config.yaml"
DEFAULT_CAMERAS = ROOT / "cameras.yaml"


def load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit(
            "PyYAML is not installed. On Windows run setup.ps1 first, or:\n"
            "  python -m pip install pyyaml"
        ) from exc
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "pipeline.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    LOGGER.info("Log file: %s", log_path)


def work_dir(cfg: dict) -> Path:
    return (ROOT / cfg.get("work_dir", "work")).resolve()


def configs_for_chunk(chunk_dir: Path) -> tuple[dict, dict]:
    """(config, cameras) of the run a chunk belongs to: the config*.yaml whose
    work_dir holds it (config_car.yaml -> cameras_car.yaml), else config.yaml."""
    parent = Path(chunk_dir).resolve().parent
    for path in sorted(ROOT.glob("config*.yaml")):
        cfg = load_yaml(path)
        if work_dir(cfg) == parent:
            cams = ROOT / path.name.replace("config", "cameras", 1)
            return cfg, load_yaml(cams if cams.exists() else ROOT / "cameras.yaml")
    return load_yaml(ROOT / "config.yaml"), load_yaml(ROOT / "cameras.yaml")


def input_dir(cfg: dict) -> Path:
    return (ROOT / cfg.get("input_dir", "input")).resolve()


def chunk_root(cfg: dict, chunk_id: str) -> Path:
    path = work_dir(cfg) / chunk_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def stage_path(cfg: dict, name: str, chunk_id: str | None = None) -> Path:
    if name == "ingest" or chunk_id is None:
        path = work_dir(cfg) / STAGE_DIRS[name]
    else:
        path = chunk_root(cfg, chunk_id) / STAGE_DIRS[name]
    path.mkdir(parents=True, exist_ok=True)
    return path


def which(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(found) if found else None


def find_in_tools(*names: str) -> Path | None:
    tools = ROOT / "tools"
    if not tools.exists():
        return None
    for name in names:
        for match in tools.rglob(name):
            if match.is_file():
                return match
    return None


def ffmpeg_bin() -> Path:
    return find_in_tools("ffmpeg.exe", "ffmpeg") or which("ffmpeg") or Path("ffmpeg")


def ffprobe_bin() -> Path:
    return find_in_tools("ffprobe.exe", "ffprobe") or which("ffprobe") or Path("ffprobe")


def colmap_cmd() -> list[str]:
    bat = find_in_tools("COLMAP.bat")
    if bat:
        return ["cmd", "/c", str(bat)]
    exe = find_in_tools("colmap.exe", "colmap") or which("colmap")
    if exe:
        return [str(exe)]
    raise FileNotFoundError(
        "COLMAP was not found. Run setup.ps1 (it downloads the official Windows build "
        "into tools/colmap) or add COLMAP.bat to PATH."
    )


def brush_bin() -> Path | None:
    return find_in_tools("brush.exe", "brush") or which("brush")


def openmvs_bin(name: str) -> Path | None:
    return find_in_tools(f"{name}.exe", name) or which(name) or which(f"{name}.exe")


def postshot_bin() -> Path | None:
    candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "Jawset Postshot" / "bin" / "postshot-cli.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Jawset Postshot" / "bin" / "postshot-cli.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return find_in_tools("postshot-cli.exe") or which("postshot-cli")


def run_cmd(args: list[str], cwd: Path | None = None) -> None:
    pretty = " ".join(str(a) for a in args)
    LOGGER.info("Running: %s", pretty)
    proc = subprocess.run(args, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {pretty}")


def probe_video(path: Path) -> dict:
    cmd = [
        str(ffprobe_bin()),
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        raw = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        data = json.loads(raw)
        stream = (data.get("streams") or [{}])[0]
        duration = float((data.get("format") or {}).get("duration") or 0)
        return {
            "codec": stream.get("codec_name"),
            "width": stream.get("width"),
            "height": stream.get("height"),
            "fps": stream.get("avg_frame_rate") or stream.get("r_frame_rate"),
            "duration": duration,
        }
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("ffprobe failed for %s: %s", path.name, exc)
        return {}


def open_path(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        LOGGER.warning("Nothing to open yet: %s", path)
        return
    LOGGER.info("Opening %s", path)
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def pause(cfg: dict, message: str = "Inspect the results, then press Enter to continue (q to stop): ") -> bool:
    if not cfg.get("pause_between_stages", True):
        return True
    if not sys.stdin.isatty():
        return True
    try:
        reply = input(f"\n{message}").strip().lower()
    except EOFError:
        return True
    if reply in {"q", "quit", "n", "no"}:
        LOGGER.info("Stopped by user.")
        return False
    return True


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def detect_camera(filename: str, cameras_cfg: dict) -> str | None:
    """Physical camera for a file: detect its label, then apply cameras.yaml `relabel`."""
    cam = _detect_label(filename, cameras_cfg)
    relabel = cameras_cfg.get("relabel") or {}
    return relabel.get(cam, cam) if cam else None


def _detect_label(filename: str, cameras_cfg: dict) -> str | None:
    name = Path(filename).name
    stem = Path(filename).stem.lower()
    explicit = cameras_cfg.get("map") or {}
    if name in explicit:
        return explicit[name]
    if filename in explicit:
        return explicit[filename]
    for cam, spec in (cameras_cfg.get("cameras") or {}).items():
        for rel in spec.get("files") or []:
            if Path(rel).name.lower() == name.lower():
                return cam
        for suffix in spec.get("suffixes") or []:
            clean = suffix.lower()
            if stem.endswith(clean) or stem.endswith(clean.replace("-", "_")):
                return cam
    for cam in CAMERA_ORDER:
        if stem.endswith(cam) or stem.endswith(cam.replace("_", "-")):
            return cam
    return None


def gather_clips(cfg: dict, cameras_cfg: dict) -> dict:
    src = input_dir(cfg)
    if not src.exists():
        raise FileNotFoundError(f"Input folder does not exist: {src}")

    clips: dict[str, dict[str, Path]] = {}
    skipped: list[str] = []
    encrypted = False
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".mp4", ".mov", ".m4v"}:
            continue
        low = path.name.lower()
        if low in {"event.mp4", "thumb.png"} or low.startswith("thumb"):
            continue
        if "encryptedclips" in str(path).lower() or "encrypted" in low:
            encrypted = True
            skipped.append(str(path))
            continue
        cam = detect_camera(path.name, cameras_cfg)
        if cam is None:
            skipped.append(str(path))
            LOGGER.warning("Could not detect camera for %s (add it to cameras.yaml)", path.name)
            continue
        match = TIMESTAMP_RE.search(path.name)
        key = match.group(1) if match else "_ungrouped"
        clips.setdefault(key, {})[cam] = path
    return {"groups": clips, "skipped": skipped, "encrypted": encrypted}


def pick_groups(cfg: dict, groups: dict) -> list[str]:
    mode = str(cfg.get("clips", "chunks")).lower()
    keys = [k for k in sorted(groups) if k != "_ungrouped"]
    if not keys:
        keys = list(groups)
    if mode in {"first", "auto"}:
        with_front = [k for k in keys if "front" in groups.get(k, {})]
        ranked = sorted(keys, key=lambda k: (-len(groups[k]), k))
        return [with_front[0] if with_front else ranked[0]]
    # Default: one chunk per Tesla minute, in time order.
    return keys



def _warn_if_non_native(path: Path, info: dict) -> None:
    """USB TeslaCam files should not carry Android tags or a viewer HUD."""
    try:
        raw = subprocess.check_output(
            [str(ffprobe_bin()), "-v", "error", "-show_entries", "format_tags",
             "-of", "json", str(path)],
            text=True, stderr=subprocess.STDOUT,
        )
        tags = (json.loads(raw).get("format") or {}).get("tags") or {}
    except Exception:  # noqa: BLE001
        tags = {}
    android = tags.get("com.android.version") or tags.get("com.android.manufacturer")
    if android or "VideoHandle" in str(tags):
        LOGGER.warning(
            "%s looks like a Tesla app share or phone re-encode (Android metadata%s), "
            "not a USB TeslaCam original. Expect a burned-in viewer bar, no SEI telemetry, "
            "and often lower resolution. Prefer the MP4s straight off the car's USB drive.",
            path.name,
            f" {android}" if android else "",
        )


def stage_ingest(cfg: dict, cameras_cfg: dict, force: bool = False) -> dict:
    dest = stage_path(cfg, "ingest")
    manifest_path = dest / "manifest.json"
    if manifest_path.exists() and not force:
        LOGGER.info("Ingest already done (%s). Use --force to redo.", manifest_path)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    found = gather_clips(cfg, cameras_cfg)
    groups = found["groups"]
    if not groups:
        raise FileNotFoundError(
            f"No TeslaCam MP4s found in {input_dir(cfg)}. "
            "Copy files such as 2025-06-01_14-22-10-front.mp4 into the input folder."
        )
    selected = pick_groups(cfg, groups)
    manifest: dict = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(input_dir(cfg)),
        "mode": cfg.get("clips", "chunks"),
        "encrypted_skipped": found["encrypted"],
        "skipped_files": found["skipped"],
        "chunks": [],
    }
    for index, key in enumerate(selected, start=1):
        chunk_id = f"chunk_{index:02d}"
        entry = {"id": chunk_id, "group": key, "cameras": {}}
        for cam, path in groups[key].items():
            info = probe_video(path)
            entry["cameras"][cam] = {"path": str(path), **info}
            _warn_if_non_native(path, info)
            LOGGER.info(
                "  %s  %s / %s  %s  %sx%s  %s  %ss",
                chunk_id, key, cam, info.get("codec"), info.get("width"),
                info.get("height"), info.get("fps"), f"{info.get('duration', 0):.1f}",
            )
        missing = [c for c in CAMERA_ORDER if c not in entry["cameras"]]
        if missing:
            LOGGER.warning("%s is missing cameras: %s", chunk_id, ", ".join(missing))
        manifest["chunks"].append(entry)
        chunk_root(cfg, chunk_id)

    if found["encrypted"]:
        LOGGER.warning(
            "Encrypted clips were skipped. Turn off dashcam encryption in the car "
            "or decrypt them before trying again."
        )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s  (%s chunk(s))", manifest_path, len(manifest["chunks"]))
    return manifest


def load_manifest(cfg: dict) -> dict:
    path = work_dir(cfg) / STAGE_DIRS["ingest"] / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("No ingest manifest yet. Run stage 1 (Ingest) first.")
    return json.loads(path.read_text(encoding="utf-8"))


def selected_chunks(cfg: dict, chunk_id: str | None) -> list[dict]:
    chunks = load_manifest(cfg)["chunks"]
    if not chunks:
        raise FileNotFoundError("Ingest found no chunks.")
    if chunk_id in {None, "", "all", "*"}:
        return chunks
    for chunk in chunks:
        if chunk["id"] == chunk_id or chunk["group"] == chunk_id:
            return [chunk]
    known = ", ".join(c["id"] for c in chunks)
    raise FileNotFoundError(f"Unknown chunk {chunk_id!r}. Known: {known}")


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Sync + range
# ---------------------------------------------------------------------------

def sync_path(cfg: dict) -> Path:
    return stage_path(cfg, "ingest") / "sync.json"


def load_sync(cfg: dict) -> dict:
    path = sync_path(cfg)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"cameras": {}, "in_ms": 0, "out_ms": None}


def include_in_recon(cameras_cfg: dict, cam: str) -> bool:
    spec = (cameras_cfg.get("cameras") or {}).get(cam) or {}
    return bool(spec.get("include_in_recon", True))


def recon_camera_names(cameras_cfg: dict, chunk: dict) -> list[str]:
    return [c for c in chunk["cameras"] if include_in_recon(cameras_cfg, c)]


def _duration_ms(info: dict) -> float:
    dur = info.get("duration") or 0
    return float(dur) * 1000.0


def master_timeline(manifest: dict) -> list[dict]:
    """Concatenate Tesla minutes onto one master timeline (front duration, else max)."""
    segs = []
    t = 0.0
    for chunk in manifest["chunks"]:
        cams = chunk["cameras"]
        if "front" in cams:
            length = _duration_ms(cams["front"])
        else:
            length = max((_duration_ms(v) for v in cams.values()), default=0)
        segs.append({"start": t, "end": t + length, "chunk_src": chunk, "length": length})
        t += length
    return segs


def lookup_source(segs: list[dict], cam: str, master_ms: float) -> tuple[Path, float] | None:
    """Return (file, local_ms) for a camera at a master-timeline time."""
    for seg in segs:
        if seg["start"] <= master_ms < seg["end"] or (master_ms == seg["end"] and master_ms == segs[-1]["end"]):
            info = seg["chunk_src"]["cameras"].get(cam)
            if not info:
                return None
            return Path(info["path"]), master_ms - seg["start"]
    return None


def stage_hudsync(cfg: dict, cameras_cfg: dict, force: bool = False) -> bool:
    """Auto-sync cameras from the burned-in HUD strip (viewer/app exports only).

    Returns True when offsets were found (or already exist from a HUD fit).
    """
    import hud_sync

    existing = load_sync(cfg)
    if existing.get("method") == "hud_events" and not force:
        LOGGER.info("HUD sync already in sync.json (use --force to redo).")
        return True
    manifest = load_manifest(cfg)
    first = manifest["chunks"][0]["cameras"]
    clips = {cam: Path(info["path"]) for cam, info in first.items()}
    master = next((c for c, spec in (cameras_cfg.get("cameras") or {}).items()
                   if spec and spec.get("ref_sensor") and c in clips), "front")
    LOGGER.info("HUD sync: reading the indicator strip of %d cameras...", len(clips))
    result = hud_sync.estimate(clips, master=master)
    if not result.get("hud_px"):
        LOGGER.info("No HUD strip found (USB TeslaCam original?); skipping HUD sync.")
        return False
    segs = master_timeline(manifest)
    hud_sync.write_sync(result, sync_path(cfg), duration_ms=segs[-1]["end"] if segs else None)
    LOGGER.info("HUD sync offsets (ms): %s",
                ", ".join(f"{c} {o:+.1f}" for c, o in result["offsets"].items()))
    try:
        tr = hud_sync.read_track(result["master"], clips[result["master"]], result["hud_px"])
        events = hud_sync.all_events(tr)
        picks = [e for e in events if e.kind != "speed"][:4] + [e for e in events if e.kind == "speed"][::8][:4]
        sheet = hud_sync.verify_sheet(clips, result["offsets"], result["hud_px"],
                                      sorted(e.t1 + 10 for e in picks),
                                      stage_path(cfg, "ingest") / "hud_sync_check.png")
        LOGGER.info("HUD sync check sheet (every row should match across cameras): %s", sheet)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not write HUD check sheet: %s", exc)
    return True


def stage_sync(cfg: dict, cameras_cfg: dict, force: bool = False) -> None:
    """Build H.264 proxies and open the visual sync + range editor."""
    from sync_editor import make_proxies, serve_sync

    if (cfg.get("sync") or {}).get("hud_auto", True):
        try:
            stage_hudsync(cfg, cameras_cfg, force=force)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("HUD sync failed (%s); falling back to the manual editor.", exc)

    manifest = load_manifest(cfg)
    dest = stage_path(cfg, "ingest") / "proxies"
    # Use the first minute of each camera as the alignment reference (offsets are global).
    first = manifest["chunks"][0]["cameras"]
    clips = {cam: Path(info["path"]) for cam, info in first.items()}
    LOGGER.info("Building H.264 proxies for the sync editor (HEVC often will not play in Chrome)...")
    proxies = make_proxies(clips, dest)
    sync = load_sync(cfg)
    # Duration: full concatenated session, so the in/out range can span the drive.
    segs = master_timeline(manifest)
    duration = segs[-1]["end"] if segs else 60_000
    state = {
        "order": [c for c in list(cameras_cfg.get("cameras") or {}) if c in first] or list(first),
        "duration_ms": duration,
        "in_ms": sync.get("in_ms") or 0,
        "out_ms": sync.get("out_ms") or duration,
        "cameras": {},
    }
    saved = sync.get("cameras") or {}
    for cam, path in proxies.items():
        probe = first[cam]
        fps_s = str(probe.get("fps") or "30/1")
        try:
            if "/" in fps_s:
                a, b = fps_s.split("/", 1)
                fps = float(a) / float(b or 1)
            else:
                fps = float(fps_s)
        except ValueError:
            fps = 30.0
        state["cameras"][cam] = {
            "proxy": f"/proxies/{cam}.mp4",
            "proxy_path": str(path),
            "offset_ms": (saved.get(cam) or {}).get("offset_ms", 0),
            "fps": fps,
            "include_in_recon": include_in_recon(cameras_cfg, cam),
        }
    LOGGER.info("Opening the sync editor. Save, then close the server (Ctrl+C) to continue.")
    serve_sync(state, {c: Path(i["proxy_path"]) for c, i in state["cameras"].items()}, sync_path(cfg))
    if not sync_path(cfg).exists():
        # User closed without saving — write defaults so later stages can run.
        default = {"cameras": {c: {"offset_ms": 0} for c in state["cameras"]}, "in_ms": 0, "out_ms": duration, "duration_ms": duration}
        sync_path(cfg).write_text(json.dumps(default, indent=2), encoding="utf-8")
        LOGGER.warning("No sync.json saved; writing zero offsets and a full-range window.")


def plan_chunks(cfg: dict) -> list[dict]:
    """Split the chosen in/out range into ~1-minute reconstruction chunks."""
    manifest = load_manifest(cfg)
    sync = load_sync(cfg)
    segs = master_timeline(manifest)
    total = segs[-1]["end"] if segs else 0
    in_ms = float(sync.get("in_ms") or 0)
    out_ms = float(sync.get("out_ms") or total)
    if out_ms <= in_ms:
        out_ms = total
    length = int(cfg.get("chunk_duration_sec") or 60) * 1000
    plan = []
    start, idx = in_ms, 1
    while start < out_ms - 200:
        end = min(start + length, out_ms)
        plan.append({"id": f"chunk_{idx:02d}", "start_ms": start, "end_ms": end})
        start = end
        idx += 1
    return plan


def rewrite_chunks_from_plan(cfg: dict, plan: list[dict]) -> dict:
    manifest = load_manifest(cfg)
    manifest["chunks"] = [{"id": p["id"], "group": f"{p['start_ms']:.0f}-{p['end_ms']:.0f}ms",
                           "start_ms": p["start_ms"], "end_ms": p["end_ms"],
                           "cameras": manifest.get("source_cameras") or {}} for p in plan]
    # Keep original per-file groups for ffmpeg lookup.
    path = work_dir(cfg) / STAGE_DIRS["ingest"] / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "source_chunks" not in raw:
        raw["source_chunks"] = raw["chunks"]
    raw["chunks"] = []
    # Represent each planned window; cameras stay as the union of source files (lookup uses source_chunks).
    # For camera lists we copy the first source group's cameras (paths are not used directly).
    template = (raw["source_chunks"] or [{}])[0].get("cameras") or {}
    for p in plan:
        raw["chunks"].append({
            "id": p["id"],
            "group": f"{int(p['start_ms'])}-{int(p['end_ms'])}ms",
            "start_ms": p["start_ms"],
            "end_ms": p["end_ms"],
            "cameras": template,
        })
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return raw


# ---------------------------------------------------------------------------
# Frames (offset-corrected, range-limited, one folder per chunk)
# ---------------------------------------------------------------------------

def stage_frames(cfg: dict, chunk_id: str | None = None, force: bool = False) -> None:
    manifest = load_manifest(cfg)
    # After sync, rebuild chunk list from the in/out window unless already planned.
    if not manifest["chunks"] or "start_ms" not in manifest["chunks"][0]:
        sources = {"source_chunks": manifest.get("source_chunks") or manifest["chunks"]}
        # stash sources
        path = work_dir(cfg) / STAGE_DIRS["ingest"] / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if "source_chunks" not in data:
            data["source_chunks"] = data["chunks"]
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        plan = plan_chunks(cfg)
        manifest = rewrite_chunks_from_plan(cfg, plan)
        LOGGER.info("Planned %s chunk(s) from the selected range.", len(plan))

    sources = load_manifest(cfg).get("source_chunks") or load_manifest(cfg)["chunks"]
    # Build timeline from the original Tesla minutes.
    fake = {"chunks": sources}
    segs = master_timeline(fake)
    sync = load_sync(cfg)
    offsets = {cam: (info or {}).get("offset_ms", 0) for cam, info in (sync.get("cameras") or {}).items()}
    fps = float(cfg.get("fps", 2))
    max_width = int(cfg.get("max_width") or 0)
    scale = f",scale='min({max_width},iw)':-2" if max_width > 0 else ""
    vf = f"fps={fps}{scale}"
    ffmpeg = str(ffmpeg_bin())
    cameras_cfg = load_yaml(ROOT / "cameras.yaml")

    for chunk in selected_chunks(cfg, chunk_id):
        dest = stage_path(cfg, "frames", chunk["id"])
        existing = list(dest.rglob("*.jpg"))
        if existing and not force:
            LOGGER.info("%s: frames already exist (%s JPEGs). Use --force to redo.", chunk["id"], len(existing))
            continue
        if force and dest.exists():
            shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
        start_ms = float(chunk.get("start_ms") or 0)
        end_ms = float(chunk.get("end_ms") or start_ms + 60_000)
        rec_cams = recon_camera_names(cameras_cfg, {"cameras": segs[0]["chunk_src"]["cameras"]})
        # Keep only the master-time window that every camera actually covers, so that
        # frame N of every camera folder is the same moment (needed by the COLMAP rig).
        # master_time = camera_time + offset  ->  a camera covers [off, cam_end + off].
        total_ms = segs[-1]["end"] if segs else end_ms
        for cam in rec_cams:
            off = float(offsets.get(cam, 0))
            cam_end = sum(_duration_ms((s["chunk_src"]["cameras"].get(cam) or {})) for s in segs) or total_ms
            start_ms = max(start_ms, off)
            end_ms = min(end_ms, cam_end + off)
        if end_ms - start_ms < 500:
            LOGGER.warning("%s: cameras barely overlap after sync offsets (%.0f-%.0f ms).", chunk["id"], start_ms, end_ms)
        LOGGER.info("%s: common synced window %.3f-%.3f s (master time)", chunk["id"], start_ms / 1000, end_ms / 1000)
        dur_s = max(0.2, (end_ms - start_ms) / 1000.0)
        for cam in rec_cams:
            off = float(offsets.get(cam, 0))
            # master_time = camera_time + offset_ms  →  camera_ss = master - offset
            src_info = lookup_source(segs, cam, start_ms)
            if not src_info:
                LOGGER.warning("%s: no source for camera %s at %.0f ms", chunk["id"], cam, start_ms)
                continue
            src, local_ms = src_info
            ss = max(0.0, (local_ms - off) / 1000.0)
            out_dir = dest / cam
            out_dir.mkdir(parents=True, exist_ok=True)
            pattern = str(out_dir / "%06d.jpg")
            LOGGER.info("%s: %s  -ss %.3f  -t %.2f  from %s", chunk["id"], cam, ss, dur_s, src.name)
            # -ss BEFORE -i: accurate input seek that resets timestamps to 0 at ss, so the
            # fps grid starts at the synced moment. (Output -ss kept the fps grid on each
            # file's own clock and quantised the sync offsets to 1/fps.)
            cmd = [ffmpeg, "-y", "-ss", f"{ss:.3f}", "-i", str(src), "-t", f"{dur_s:.3f}",
                   "-vf", vf, "-qscale:v", "2", pattern]
            try:
                run_cmd(cmd)
            except RuntimeError:
                LOGGER.warning("Retrying %s with -hwaccel none", src.name)
                run_cmd([ffmpeg, "-y", "-hwaccel", "none", "-ss", f"{ss:.3f}", "-i", str(src),
                         "-t", f"{dur_s:.3f}", "-vf", vf, "-qscale:v", "2", pattern])
        total = len(list(dest.rglob("*.jpg")))
        if total == 0:
            raise RuntimeError(
                f"{chunk['id']}: FFmpeg wrote no frames. If the clips are HEVC/H.265, "
                "install a full FFmpeg build (setup.ps1 uses Gyan.FFmpeg) and try again."
            )
        LOGGER.info("%s: extracted %s frames into %s", chunk["id"], total, dest)
        # Frame k (1-based file name) shows master time start_ms + (k - 1) / fps.
        (dest.parent / "frames_timing.json").write_text(json.dumps(
            {"start_ms": start_ms, "end_ms": end_ms, "fps": fps,
             "note": "frame N.jpg is at master time start_ms + (N-1)*1000/fps"}, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def _load_image(path: Path):
    from PIL import Image
    return Image.open(path).convert("RGB")


def _white_mask(size) -> "Image.Image":
    from PIL import Image
    return Image.new("L", size, 255)


def _apply_band(mask, band, black=0):
    from PIL import ImageDraw
    w, h = mask.size
    l, t, r, b = band
    ImageDraw.Draw(mask).rectangle([int(l * w), int(t * h), int(r * w) - 1, int(b * h) - 1], fill=black)
    return mask



def _hud_bottom_px(image, cfg) -> int:
    """Return how many bottom rows to mask for a burned-in Tesla viewer HUD.

    config mask.hud_bottom:
      auto (default) — detect a dark full-width bar; 0 if none
      0 / false      — off
      <int>          — always mask this many pixels
    """
    from PIL import Image
    spec = (cfg.get("mask") or {}).get("hud_bottom", "auto")
    if spec in (0, "0", False, "false", "off", None, ""):
        return 0
    if isinstance(spec, (int, float)) or (isinstance(spec, str) and str(spec).isdigit()):
        return max(0, int(spec))
    # auto-detect
    gray = image.convert("L")
    w, h = gray.size
    pix = gray.load()
    # Use side gutters: viewer icons sit inset, the bar itself is near-black.
    gw = max(8, w // 20)
    bar = 0
    for y in range(h - 1, max(-1, h - int(h * 0.22)), -1):
        left = sum(pix[x, y] for x in range(0, gw)) / gw
        right = sum(pix[x, y] for x in range(w - gw, w)) / gw
        # 10th-percentile-ish of a sparse sample across the row
        sample = [pix[x, y] for x in range(0, w, max(1, w // 80))]
        sample.sort()
        p10 = sample[max(0, len(sample) // 10)]
        if left < 20 and right < 20 and p10 < 25:
            bar = h - y
        elif bar >= int(h * 0.05):
            break
        else:
            # still in padding / anti-alias before a real bar is confirmed
            if bar:
                bar = h - y
    # Pad a couple of pixels past the top edge of the bar.
    if bar >= int(h * 0.05):
        return min(h, bar + 3)
    return 0


def _apply_hud(mask, px: int):
    from PIL import ImageDraw
    if px <= 0:
        return mask
    draw = ImageDraw.Draw(mask)
    w, h = mask.size
    draw.rectangle((0, h - px, w, h), fill=0)
    return mask


def _load_ego_template(cfg: dict, cam: str, size) -> "Image.Image | None":
    from PIL import Image
    folder = ROOT / ((cfg.get("mask") or {}).get("ego_templates") or "masks/ego")
    for name in (f"{cam}.png", f"{cam}.jpg"):
        path = folder / name
        if path.is_file():
            return Image.open(path).convert("L").resize(size)
    return None


def _dilate(mask, px: int):
    if px <= 0:
        return mask
    try:
        from PIL import ImageFilter
        return mask.filter(ImageFilter.MinFilter(px * 2 + 1))  # shrink keep (white), grow black
    except Exception:
        return mask


def _yolo_model(cfg: dict):
    mask_cfg = cfg.get("mask") or {}
    if not mask_cfg.get("yolo", True):
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        LOGGER.warning("ultralytics is not installed; ego-band masks only. Run setup.ps1 for YOLO.")
        return None
    model_name = mask_cfg.get("yolo_model") or "yolov8n-seg.pt"
    LOGGER.info("Loading YOLO model %s", model_name)
    return YOLO(model_name)


def _yolo_mask(model, image_path: Path, cfg: dict, size) -> "Image.Image":
    from PIL import Image
    import numpy as np
    mask_cfg = cfg.get("mask") or {}
    names = mask_cfg.get("classes") or list(YOLO_CLASS_IDS)
    ids = [YOLO_CLASS_IDS[n] for n in names if n in YOLO_CLASS_IDS]
    result = model.predict(str(image_path), conf=float(mask_cfg.get("yolo_conf") or 0.35),
                           classes=ids, verbose=False)[0]
    m = np.ones((size[1], size[0]), dtype=np.uint8) * 255
    if result.masks is not None:
        max_frac = float(mask_cfg.get("yolo_max_area") or 0.5)
        for seg in result.masks.data:
            obj = np.array(Image.fromarray((seg.cpu().numpy() * 255).astype("uint8")).resize(size))
            # Ignore implausible giant detections (night glare, the ego car's own body).
            if (obj > 127).mean() > max_frac:
                continue
            # Object pixels become black (excluded); everything else stays white.
            m = np.minimum(m, 255 - obj)
    return Image.fromarray(m)


def stage_masks(cfg: dict, chunk_id: str | None = None, force: bool = False) -> None:
    from PIL import Image, ImageDraw, ImageEnhance
    mask_cfg = cfg.get("mask") or {}
    if mask_cfg.get("sam2"):
        LOGGER.warning(
            "SAM 2 is optional and off by default on Windows (often needs a source build). "
            "This starter uses YOLO-seg only. Leave mask.sam2: false unless you add SAM 2 yourself."
        )
    model = _yolo_model(cfg)
    dilate = int(mask_cfg.get("dilate_px") or 0)
    cameras_cfg = load_yaml(ROOT / "cameras.yaml")

    for chunk in selected_chunks(cfg, chunk_id):
        frames = stage_path(cfg, "frames", chunk["id"])
        dest = stage_path(cfg, "masks", chunk["id"])
        overlays = dest / "overlays"
        if list(dest.glob("*/*.png")) and not force:
            LOGGER.info("%s: masks already exist. Use --force to redo.", chunk["id"])
            continue
        overlays.mkdir(parents=True, exist_ok=True)
        contact_tiles = []
        hud_cache = {}
        for cam_dir in sorted(p for p in frames.iterdir() if p.is_dir()):
            cam = cam_dir.name
            out_cam = dest / cam
            over_cam = overlays / cam
            out_cam.mkdir(parents=True, exist_ok=True)
            over_cam.mkdir(parents=True, exist_ok=True)
            images = sorted(cam_dir.glob("*.jpg"))
            keep_names = {f"{im.name}.png" for im in images}
            for stale in out_cam.glob("*.png"):   # left over from an earlier fps
                if stale.name not in keep_names:
                    stale.unlink()
            static_ego = None
            for idx, img_path in enumerate(images):
                im = _load_image(img_path)
                mask = _white_mask(im.size)
                tmpl = _load_ego_template(cfg, cam, im.size)
                if tmpl is not None:
                    from PIL import ImageChops
                    mask = ImageChops.darker(mask, tmpl)
                elif mask_cfg.get("ego_auto", True) and cam in EGO_BANDS:
                    mask = _apply_band(mask, EGO_BANDS[cam])
                # Burned-in Tesla app/viewer chrome (app exports), not USB originals.
                if idx == 0:
                    hud_cache[cam] = _hud_bottom_px(im, cfg)
                    if hud_cache[cam]:
                        LOGGER.info("%s: masking %s px Tesla viewer HUD on %s", chunk["id"], hud_cache[cam], cam)
                mask = _apply_hud(mask, hud_cache.get(cam, 0))
                if model is not None:
                    try:
                        yolo = _yolo_mask(model, img_path, cfg, im.size)
                        import numpy as np
                        mask = Image.fromarray(np.minimum(np.array(mask), np.array(yolo)))
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.warning("YOLO failed on %s: %s", img_path.name, exc)
                mask = _dilate(mask, dilate)
                # COLMAP expects image.jpg.png next to the same relative path.
                mask.save(out_cam / f"{img_path.name}.png")
                if idx % max(1, len(images) // 6) == 0:
                    tint = im.copy()
                    red = Image.new("RGB", im.size, (180, 30, 30))
                    inv = mask.point(lambda p: 180 if p < 128 else 0)
                    tint.paste(red, mask=inv)
                    tint.thumbnail((320, 200))
                    contact_tiles.append(tint)
                    tint.save(over_cam / img_path.name)
        if contact_tiles:
            sheet = _contact_sheet(contact_tiles)
            sheet.save(dest / "contact_sheet.jpg")
            LOGGER.info("%s: wrote mask contact sheet %s", chunk["id"], dest / "contact_sheet.jpg")


def _contact_sheet(tiles, cols: int = 4):
    from PIL import Image
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), (16, 16, 18))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
    return sheet


# ---------------------------------------------------------------------------
# COLMAP align + trajectory
# ---------------------------------------------------------------------------

def _vehicle_from_cam(spec: dict):
    """Rotation (3x3) and position of a camera in the vehicle frame (X fwd, Y left, Z up).

    COLMAP cameras look down +Z with +X right and +Y down. yaw_deg turns the
    optical axis from straight ahead towards the left; pitch_deg tilts it up.
    """
    import math
    yaw = math.radians(float(spec.get("yaw_deg", 0.0)))
    pitch = math.radians(float(spec.get("pitch_deg", 0.0)))
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    z = [cp * cy, cp * sy, sp]                 # optical axis
    x = [sy, -cy, 0.0]                         # image right
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]  # z cross x = down
    R = [[x[i], y[i], z[i]] for i in range(3)]  # columns are camera axes
    pos = [float(v) for v in (spec.get("position") or [0.0, 0.0, 0.0])]
    return R, pos


def _R_to_q(R):
    import math
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        q = [0.25 * S, (R[2][1] - R[1][2]) / S, (R[0][2] - R[2][0]) / S, (R[1][0] - R[0][1]) / S]
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        S = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        q = [(R[2][1] - R[1][2]) / S, 0.25 * S, (R[0][1] + R[1][0]) / S, (R[0][2] + R[2][0]) / S]
    elif R[1][1] > R[2][2]:
        S = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        q = [(R[0][2] - R[2][0]) / S, (R[0][1] + R[1][0]) / S, 0.25 * S, (R[1][2] + R[2][1]) / S]
    else:
        S = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        q = [(R[1][0] - R[0][1]) / S, (R[0][2] + R[2][0]) / S, (R[1][2] + R[2][1]) / S, 0.25 * S]
    n = math.sqrt(sum(v * v for v in q))
    q = [v / n for v in q]
    return q if q[0] >= 0 else [-v for v in q]


def cam_from_rig_pose(ref_spec: dict, cam_spec: dict):
    """cam_from_rig (quaternion wxyz, translation) where the rig frame is the reference camera."""
    Rr, pr = _vehicle_from_cam(ref_spec)
    Rc, pc = _vehicle_from_cam(cam_spec)
    # cam_from_rig = cam_from_vehicle * vehicle_from_ref
    RcT = [[Rc[j][i] for j in range(3)] for i in range(3)]
    R = [[sum(RcT[i][k] * Rr[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    d = [pr[i] - pc[i] for i in range(3)]
    t = [sum(RcT[i][k] * d[k] for k in range(3)) for i in range(3)]
    return _R_to_q(R), t


def write_rig_config(cameras_cfg: dict, cams: list[str], dest: Path, use_prior: bool = True) -> Path:
    rig = {"cameras": []}
    approx = cameras_cfg.get("approximate_rig") or {}
    ref = None
    for cam, spec in (cameras_cfg.get("cameras") or {}).items():
        if spec.get("ref_sensor") and cam in cams:
            ref = cam
            break
    if not ref:
        ref = "front" if "front" in cams else cams[0]
    have_prior = use_prior and all(c in approx and "yaw_deg" in (approx[c] or {}) for c in cams)
    if use_prior and not have_prior and approx:
        LOGGER.warning("approximate_rig is incomplete or uses the old format; letting COLMAP estimate the rig.")
    for cam in sorted(cams, key=lambda c: c != ref):
        entry = {"image_prefix": f"{cam}/"}
        if cam == ref:
            entry["ref_sensor"] = True
        elif have_prior:
            q, t = cam_from_rig_pose(approx[ref], approx[cam])
            entry["cam_from_rig_rotation"] = [round(v, 6) for v in q]
            entry["cam_from_rig_translation"] = [round(v, 4) for v in t]
        rig["cameras"].append(entry)
    dest.write_text(json.dumps([rig], indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s rig config to %s",
                "APPROXIMATE (not factory calibration)" if have_prior else "pose-free", dest)
    return dest


def _colmap(args: list[str], use_gpu: bool | None = None) -> None:
    cmd = colmap_cmd() + args
    if use_gpu is False:
        # Inject CPU fallback flags when present in the subcommand.
        if "feature_extractor" in args:
            cmd += ["--FeatureExtraction.use_gpu", "0"]
        if any(x.endswith("matcher") for x in args):
            cmd += ["--FeatureMatching.use_gpu", "0"]
    run_cmd(cmd)


def _q_to_R(qw, qx, qy, qz):
    n = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5 or 1.0
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]


def _cam_to_world(qw, qx, qy, qz, tx, ty, tz):
    R = _q_to_R(qw, qx, qy, qz)
    # C = -R^T t
    cx = -(R[0][0] * tx + R[1][0] * ty + R[2][0] * tz)
    cy = -(R[0][1] * tx + R[1][1] * ty + R[2][1] * tz)
    cz = -(R[0][2] * tx + R[1][2] * ty + R[2][2] * tz)
    # c2w rotation is R^T
    m = [0.0] * 16
    for i in range(3):
        for j in range(3):
            m[j * 4 + i] = R[i][j]  # transpose into column-major? Three.js wants column-major via fromArray
            # three.Matrix4.fromArray is column-major: index i+j*4 is column j row i
            # We want columns of R^T, i.e. rows of R.
        m[12], m[13], m[14], m[15] = cx, cy, cz, 1.0
    # Fix: set rotation in column-major as R^T
    m = [R[0][0], R[1][0], R[2][0], 0,
         R[0][1], R[1][1], R[2][1], 0,
         R[0][2], R[1][2], R[2][2], 0,
         cx, cy, cz, 1]
    return m, (cx, cy, cz)


def export_trajectory(sparse_dir: Path, dest: Path, fps: float, ref: str = "front") -> int:
    txt = sparse_dir / "images.txt"
    if not txt.exists():
        LOGGER.warning("No images.txt in %s — skip trajectory export", sparse_dir)
        return 0
    frames = []
    lines = txt.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        parts = line.split()
        if len(parts) >= 10:
            name = parts[9]
            if ref not in name.replace("\\", "/"):
                i += 2
                continue
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            c2w, (cx, cy, cz) = _cam_to_world(qw, qx, qy, qz, tx, ty, tz)
            # Frame index from filename if possible.
            stem = Path(name).stem
            try:
                idx = int(stem)
            except ValueError:
                idx = len(frames)
            frames.append({
                "name": name,
                "t": idx / max(fps, 0.001),
                "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                "tx": tx, "ty": ty, "tz": tz,
                "camera_to_world": c2w,
                "center": [cx, cy, cz],
            })
        i += 2
    frames.sort(key=lambda f: f["t"])
    dest.write_text(json.dumps({"ref_camera": ref, "fps": fps, "frames": frames}, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s poses to %s", len(frames), dest)
    return len(frames)


def _read_model_summary(model_dir: Path) -> dict:
    """Per-camera registered image counts and point count from a COLMAP binary model."""
    import struct
    out = {"images": 0, "points": 0, "per_camera": {}, "names": []}
    ib = model_dir / "images.bin"
    if ib.exists():
        data = ib.read_bytes()
        n = struct.unpack_from("<Q", data, 0)[0]
        off = 8
        for _ in range(n):
            off += 4 + 8 * 7 + 4
            end = data.index(b"\x00", off)
            name = data[off:end].decode("utf-8", "replace")
            off = end + 1
            npts = struct.unpack_from("<Q", data, off)[0]
            off += 8 + npts * 24
            cam = name.replace("\\", "/").split("/")[0]
            out["per_camera"][cam] = out["per_camera"].get(cam, 0) + 1
            out["names"].append(name)
        out["images"] = n
    pb = model_dir / "points3D.bin"
    if pb.exists():
        with pb.open("rb") as fh:
            out["points"] = struct.unpack("<Q", fh.read(8))[0]
    return out


def _promote_largest_model(dest: Path) -> dict:
    """COLMAP may split a hard clip into several models; make the largest one model 0."""
    models = [d for d in dest.iterdir() if d.is_dir() and d.name.isdigit() and (d / "images.bin").exists()]
    if not models:
        return {}
    summaries = {d.name: _read_model_summary(d) for d in models}
    for name in sorted(summaries, key=lambda k: int(k)):
        s = summaries[name]
        LOGGER.info("  model %s: %s images, %s points  %s", name, s["images"], s["points"],
                    ", ".join(f"{c}={n}" for c, n in sorted(s["per_camera"].items())))
    best = max(summaries, key=lambda k: (summaries[k]["images"], summaries[k]["points"]))
    if best != "0":
        tmp = dest / "_swap"
        (dest / "0").rename(tmp)
        (dest / best).rename(dest / "0")
        tmp.rename(dest / best)
        LOGGER.info("Largest model was %s; it is now model 0 (the old 0 is now %s).", best, best)
    summary = summaries[best]
    summary["num_models"] = len(models)
    return summary


COLMAP_MODEL_IDS = {"SIMPLE_PINHOLE": 0, "PINHOLE": 1, "SIMPLE_RADIAL": 2, "RADIAL": 3, "OPENCV": 4,
                    "OPENCV_FISHEYE": 5, "FULL_OPENCV": 6, "FOV": 7, "SIMPLE_RADIAL_FISHEYE": 8,
                    "RADIAL_FISHEYE": 9, "THIN_PRISM_FISHEYE": 10}


def _apply_fixed_intrinsics(db: Path, cameras_cfg: dict) -> bool:
    """Write cameras.yaml `intrinsics` into the database. True if all cameras got one."""
    import sqlite3
    import numpy as np
    spec = cameras_cfg.get("intrinsics") or {}
    if not spec:
        return False
    ref_w = float(spec.get("reference_width") or 0)
    con = sqlite3.connect(str(db))
    try:
        cam_of = {}
        for cid, name in con.execute("select camera_id, name from images"):
            cam_of.setdefault(cid, name.replace("\\", "/").split("/")[0])
        done = 0
        for cid, (w, h) in {r[0]: (r[1], r[2]) for r in con.execute("select camera_id, width, height from cameras")}.items():
            entry = spec.get(cam_of.get(cid, ""))
            if not entry:
                continue
            params = [float(x) for x in entry["params"]]
            k = (w / ref_w) if ref_w else 1.0
            params[0:3] = [params[0] * k, params[1] * k, params[2] * k]
            con.execute("update cameras set model=?, params=?, prior_focal_length=1 where camera_id=?",
                        (COLMAP_MODEL_IDS[entry["model"].upper()], np.array(params, np.float64).tobytes(), cid))
            done += 1
        con.commit()
    finally:
        con.close()
    LOGGER.info("Fixed intrinsics from cameras.yaml applied to %d/%d cameras.", done, len(cam_of))
    return done == len(cam_of) and done > 0


def _feature_frames(images: Path, spec: dict, dest: Path) -> Path:
    """Images used only for feature detection (colors still come from 01_frames).

    spec maps camera -> mode, "*" = default:
      none         use the frame as-is
      clahe        luminance + local contrast (night footage)
      green_clahe  green channel + local contrast: ignores the red tail-light
                   pool that moves with the car on the rear camera
    """
    import cv2
    if not spec or all(str(v).lower() == "none" for v in spec.values()):
        return images
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    for cam_dir in sorted(p for p in images.iterdir() if p.is_dir()):
        mode = str(spec.get(cam_dir.name, spec.get("*", "none"))).lower()
        out_dir = dest / cam_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        names = {f.name for f in cam_dir.glob("*.jpg")}
        for stale in out_dir.glob("*.jpg"):   # left over from an earlier fps
            if stale.name not in names:
                stale.unlink()
        for src in sorted(cam_dir.glob("*.jpg")):
            out = out_dir / src.name
            im = cv2.imread(str(src))
            if mode == "green_clahe":
                g = clahe.apply(im[:, :, 1])
            elif mode == "clahe":
                g = clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            else:
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(str(out), cv2.merge([g, g, g]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    LOGGER.info("Feature images (%s) in %s", ", ".join(f"{k}={v}" for k, v in spec.items()), dest)
    return dest


def color_gains(frames_dir: Path, cam: str) -> "list[float]":
    """Constant per-camera white balance (gray world over the whole clip).
    Used for cameras whose picture is tinted by the car's own lights."""
    import numpy as np
    from PIL import Image
    files = sorted((frames_dir / cam).glob("*.jpg"))[::3]
    if not files:
        return [1.0, 1.0, 1.0]
    acc = np.zeros(3)
    for f in files:
        a = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
        acc += a.reshape(-1, 3).mean(axis=0)
    m = acc / len(files)
    g = m.mean() / np.maximum(m, 1e-6)
    return [float(x) for x in np.clip(g, 0.4, 2.5)]


def _retriangulate(db: Path, images: Path, src: Path, dst: Path, fixed_intr: bool = False,
                   fixed_rig: bool = False) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    _colmap(["point_triangulator", "--database_path", str(db), "--image_path", str(images),
             "--input_path", str(src), "--output_path", str(dst),
             "--Mapper.ba_refine_sensor_from_rig", "0" if fixed_rig else "1"]
            + (["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"] if fixed_intr else []))


def _refine_global_model(cfg: dict, cameras_cfg: dict, chunk: dict, db: Path, images: Path, model_dir: Path,
                         fixed_intr: bool = False, fixed_rig: bool = False) -> None:
    """Global SfM post-pass: re-triangulate (many more points), then repair scale
    breaks along the path with HUD speed when the clip has a HUD strip."""
    work = model_dir.parent / "_refine"
    if work.exists():
        shutil.rmtree(work)
    tri = work / "tri"
    _retriangulate(db, images, model_dir, tri, fixed_intr, fixed_rig)
    _colmap(["model_converter", "--input_path", str(tri), "--output_path", str(tri), "--output_type", "TXT"])
    final = tri
    ref = next((c for c, spec in (cameras_cfg.get("cameras") or {}).items() if spec and spec.get("ref_sensor")), "front")
    master_video = Path((chunk.get("cameras") or {}).get(ref, {}).get("path", ""))
    timing = model_dir.parent.parent / "frames_timing.json"
    if (cfg.get("colmap") or {}).get("hud_metric_fix", True) and master_video.is_file() and timing.exists():
        try:
            import metric_fix
            fixed = work / "fixed"
            info = metric_fix.repair(tri, model_dir.parent.parent, master_video, fixed, ref=ref)
            if info["bad_steps"]:
                tri2 = work / "tri2"
                _retriangulate(db, images, fixed, tri2, fixed_intr, fixed_rig)
                final = tri2
                shutil.copy2(fixed / "metric.json", tri2 / "metric.json")
            else:
                shutil.copy2(fixed / "metric.json", tri / "metric.json")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("HUD speed scale repair skipped: %s", exc)
    for f in model_dir.iterdir():
        if f.is_file():
            f.unlink()
    for f in final.iterdir():
        if f.is_file() and f.suffix in {".bin", ".json"}:
            shutil.copy2(f, model_dir / f.name)
    shutil.rmtree(work, ignore_errors=True)


def stage_align(cfg: dict, cameras_cfg: dict, chunk_id: str | None = None, force: bool = False) -> None:
    cc = cfg.get("colmap") or {}
    gpu_pref = str(cc.get("use_gpu", "auto")).lower()
    for chunk in selected_chunks(cfg, chunk_id):
        images = stage_path(cfg, "frames", chunk["id"])
        masks = stage_path(cfg, "masks", chunk["id"])
        dest = stage_path(cfg, "align", chunk["id"])
        sparse0 = dest / "0"
        if (sparse0 / "images.bin").exists() and not force:
            LOGGER.info("%s: sparse model already exists. Use --force to redo.", chunk["id"])
            continue
        db = dest / "database.db"
        if db.exists():
            db.unlink()
        # Drop models from an earlier run so they cannot be mixed with the new ones.
        if dest.exists():
            for old in dest.iterdir():
                if old.is_dir() and (old.name.isdigit() or old.name == "_swap"):
                    shutil.rmtree(old)
        rig_json = dest / "rig_config.json"
        cams = [p.name for p in images.iterdir() if p.is_dir()]
        write_rig_config(cameras_cfg, cams, rig_json)
        feat_images = _feature_frames(images, cc.get("feature_preprocess") or {},
                                      stage_path(cfg, "align", chunk["id"]).parent / "01_frames_feat")
        feat = [
            "feature_extractor",
            "--database_path", str(db),
            "--image_path", str(feat_images),
            "--ImageReader.single_camera_per_folder", "1",
            "--ImageReader.camera_model", str(cc.get("camera_model") or "OPENCV"),
        ]
        ftype = str(cc.get("features") or "sift").lower()
        if ftype.startswith("aliked"):
            feat += ["--FeatureExtraction.type", "ALIKED_N16ROT",
                     "--AlikedExtraction.max_num_features", str(cc.get("max_features") or 4096)]
        else:
            feat += ["--SiftExtraction.max_num_features", str(cc.get("max_features") or 8192),
                     "--SiftExtraction.peak_threshold", str(cc.get("sift_peak_threshold") or 0.00667)]
        if (masks / cams[0]).exists():
            feat += ["--ImageReader.mask_path", str(masks)]
        try:
            _colmap(feat, use_gpu=False if gpu_pref in {"no", "0", "false"} else None)
        except RuntimeError:
            if gpu_pref == "auto":
                LOGGER.warning("GPU SIFT failed (possible missing sm_120 kernels). Retrying on CPU.")
                _colmap(feat, use_gpu=False)
            else:
                raise
        fixed_intr = _apply_fixed_intrinsics(db, cameras_cfg)
        _colmap(["rig_configurator", "--database_path", str(db), "--rig_config_path", str(rig_json)])
        overlap = str(cc.get("sequential_overlap") or 15)
        match_extra = ["--FeatureMatching.type", "ALIKED_LIGHTGLUE"] if ftype.startswith("aliked") else []
        try:
            _colmap(["sequential_matcher", "--database_path", str(db),
                     "--SequentialMatching.overlap", overlap,
                     "--SequentialMatching.quadratic_overlap", "1"] + match_extra,
                    use_gpu=False if gpu_pref in {"no", "0", "false"} else None)
        except RuntimeError:
            if gpu_pref == "auto":
                _colmap(["sequential_matcher", "--database_path", str(db),
                         "--SequentialMatching.overlap", overlap] + match_extra, use_gpu=False)
            else:
                raise
        mapper = str(cc.get("mapper") or "incremental")
        dest.mkdir(parents=True, exist_ok=True)
        refine = "1" if cc.get("ba_refine_sensor_from_rig", True) else "0"
        # Relaxed start-up thresholds help low-texture night / low-resolution clips.
        mapper_extra = []
        for key, opt in (("init_min_tri_angle", "Mapper.init_min_tri_angle"),
                         ("init_min_num_inliers", "Mapper.init_min_num_inliers"),
                         ("abs_pose_min_num_inliers", "Mapper.abs_pose_min_num_inliers"),
                         ("min_num_matches", "Mapper.min_num_matches")):
            if cc.get(key) is not None:
                mapper_extra += [f"--{opt}", str(cc[key])]
        if mapper == "global":
            # view_graph_calibrator is off by default: on the 2026-11-28 night test clip
            # it cut the model to ~1.3k points and broke the path in ten places.
            if cc.get("view_graph_calibrator", False):
                try:
                    _colmap(["view_graph_calibrator", "--database_path", str(db)])
                except RuntimeError:
                    LOGGER.warning("view_graph_calibrator failed; continuing with global_mapper anyway.")
            _colmap(["global_mapper", "--database_path", str(db),
                     "--image_path", str(images), "--output_path", str(dest),
                     "--GlobalMapper.min_num_matches", str(cc.get("global_min_num_matches") or 40)]
                    + (["--GlobalMapper.ba_refine_focal_length", "0",
                        "--GlobalMapper.ba_refine_extra_params", "0"] if fixed_intr else []))
        else:
            _colmap(["mapper", "--database_path", str(db),
                     "--image_path", str(images), "--output_path", str(dest),
                     "--Mapper.ba_refine_sensor_from_rig", refine] + mapper_extra
                    + (["--Mapper.ba_refine_focal_length", "0",
                        "--Mapper.ba_refine_extra_params", "0"] if fixed_intr else []))
        summary = _promote_largest_model(dest)
        model_dir = dest / "0" if (dest / "0").exists() else dest
        fixed_rig = False
        if (mapper == "global" and cc.get("fix_rig_translation", True) and (model_dir / "images.bin").exists()
                and cameras_cfg.get("approximate_rig")):
            # Pass 2: keep the solved rig ROTATIONS, pin the camera POSITIONS to the
            # measured layout (metres) and solve again with the rig held fixed.
            import rig_fix
            _colmap(["model_converter", "--input_path", str(model_dir), "--output_path", str(model_dir),
                     "--output_type", "TXT"])
            ref = next((c for c, sp in (cameras_cfg.get("cameras") or {}).items() if sp and sp.get("ref_sensor")), "front")
            fixed_json = dest / "rig_config_fixed.json"
            report = rig_fix.write(model_dir, cameras_cfg, ref, fixed_json)
            LOGGER.info("Rig pass 2 (solved rotations + measured positions): %s",
                        ", ".join(f"{c} {v['yaw_deg_vs_ref']:+.0f} deg/{v['baseline_m']:.2f} m" for c, v in report.items()))
            (dest / "rig_solved.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            for old in dest.iterdir():
                if old.is_dir() and old.name.isdigit():
                    shutil.rmtree(old)
            _colmap(["rig_configurator", "--database_path", str(db), "--rig_config_path", str(fixed_json)])
            _colmap(["global_mapper", "--database_path", str(db),
                     "--image_path", str(images), "--output_path", str(dest),
                     "--GlobalMapper.min_num_matches", str(cc.get("global_min_num_matches") or 40),
                     "--GlobalMapper.refine_sensor_from_rig", "0"]
                    + (["--GlobalMapper.ba_refine_focal_length", "0",
                        "--GlobalMapper.ba_refine_extra_params", "0"] if fixed_intr else []))
            summary = _promote_largest_model(dest)
            model_dir = dest / "0" if (dest / "0").exists() else dest
            fixed_rig = True
        if mapper == "global" and (model_dir / "images.bin").exists():
            _refine_global_model(cfg, cameras_cfg, chunk, db, images, model_dir, fixed_intr, fixed_rig)
            summary = _read_model_summary(model_dir) or summary
        if summary:
            (dest / "summary.json").write_text(json.dumps(
                {k: v for k, v in summary.items() if k != "names"}, indent=2), encoding="utf-8")
        _colmap(["model_converter", "--input_path", str(model_dir),
                 "--output_path", str(model_dir), "--output_type", "TXT"])
        _colmap(["model_converter", "--input_path", str(model_dir),
                 "--output_path", str(model_dir / "sparse.ply"), "--output_type", "PLY"])
        export_trajectory(model_dir, model_dir / "trajectory.json", float(cfg.get("fps") or 2),
                          ref="front")
        n = int((summary or {}).get("images") or 0)
        LOGGER.info("%s: registered %s images, %s points.", chunk["id"], n, (summary or {}).get("points"))
        if n == 0:
            LOGGER.warning(
                "No cameras registered. Forward-only driving with little side overlap often fails. "
                "Try a slower clip, a higher fps, or a shorter in/out range."
            )


# ---------------------------------------------------------------------------
# Dense mesh (optional)
# ---------------------------------------------------------------------------

def _masked_frames(images: Path, masks: Path, dest: Path, white_balance: list | None = None) -> Path:
    """Copy of the frames with masked pixels (ego car, HUD, padding, movers) set
    to black, so dense matching cannot put the car or the viewer bar into 3D."""
    from PIL import Image, ImageChops
    import numpy as np
    if not masks.exists() or not any(masks.glob("*/*.png")):
        return images
    balance = {c: color_gains(images, c) for c in (white_balance or [])}
    for src in images.glob("*/*.jpg"):
        out = dest / src.parent.name / src.name
        mpath = masks / src.parent.name / f"{src.name}.png"
        if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src).convert("RGB")
        if src.parent.name in balance:
            a = np.asarray(im, dtype=np.float32) * np.array(balance[src.parent.name], np.float32)
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if mpath.exists():
            m = Image.open(mpath).convert("L").resize(im.size)
            im = ImageChops.multiply(im, Image.merge("RGB", (m, m, m)))
        im.save(out, quality=95)
    return dest


def _colmap_dense(ws: Path, mesh_cfg: dict) -> Path:
    """COLMAP PatchMatch stereo (CUDA) + fusion on a dense_prep pinhole workspace.

    `ws` holds images/<cam>/*.jpg and sparse/*.txt (dense_prep.py). Writes
    ws/stereo/... and ws/fused.ply (+ .vis, which OpenMVS' InterfaceCOLMAP reads).
    mesh.colmap_max_image_size caps the long side (-1 = full), mesh.colmap_sources
    the number of source views per reference image.
    """
    names = [ln.split()[-1] for ln in (ws / "sparse" / "images.txt").read_text(encoding="utf-8").splitlines()
             if ln and not ln.startswith("#") and ln.split()[-1].lower().endswith((".jpg", ".png"))]
    stereo = ws / "stereo"
    subdirs = sorted({str(Path(n).parent) for n in names})
    for kind in ("depth_maps", "normal_maps", "consistency_graphs"):
        for sd in subdirs:
            (stereo / kind / sd).mkdir(parents=True, exist_ok=True)
    n_src = int(mesh_cfg.get("colmap_sources") or 20)
    (stereo / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, {n_src}\n" for n in names), encoding="utf-8")
    (stereo / "fusion.cfg").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    size = str(int(mesh_cfg.get("colmap_max_image_size") or -1))
    # mesh.colmap_iterations (default 5) trades depth quality for time (~linear).
    extra = ["--PatchMatchStereo.num_iterations", str(int(mesh_cfg["colmap_iterations"]))]         if mesh_cfg.get("colmap_iterations") else []
    _colmap(["patch_match_stereo", "--workspace_path", str(ws), "--workspace_format", "COLMAP",
             "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.max_image_size", size,
             "--PatchMatchStereo.gpu_index", str(mesh_cfg.get("colmap_gpu_index", 0))] + extra)
    fused = ws / "fused.ply"
    _colmap(["stereo_fusion", "--workspace_path", str(ws), "--workspace_format", "COLMAP",
             "--input_type", "geometric", "--output_path", str(fused),
             "--StereoFusion.max_image_size", size])
    if not fused.exists():
        raise RuntimeError(f"COLMAP stereo_fusion wrote no {fused}")
    return fused


def stage_dense(cfg: dict, chunk_id: str | None = None, force: bool = False, explicit: bool = False) -> None:
    mesh_cfg = cfg.get("mesh") or {}
    if not mesh_cfg.get("enabled", False) and not explicit:
        LOGGER.info("Dense mesh is off by default. Enable mesh.enabled or run menu item 7.")
        return
    for chunk in selected_chunks(cfg, chunk_id):
        images = stage_path(cfg, "frames", chunk["id"])
        sparse = stage_path(cfg, "align", chunk["id"])
        model_dir = sparse / "0" if (sparse / "0").exists() else sparse
        dense_dir = stage_path(cfg, "dense", chunk["id"])
        mesh_dir = stage_path(cfg, "mesh", chunk["id"])
        if list(mesh_dir.glob("*.obj")) and not force:
            LOGGER.info("%s: mesh already exists. Use --force to redo.", chunk["id"])
            continue
        undist = dense_dir / "undistorted"
        if force:  # stale depth maps / meshes from an older model would be mixed in
            for old in list(dense_dir.glob("*.dmap")) + list(dense_dir.glob("*.mvs")) + list(dense_dir.glob("*.ply")):
                old.unlink()
            shutil.rmtree(undist, ignore_errors=True)
        if force:
            shutil.rmtree(dense_dir / "masked_frames", ignore_errors=True)
        masked = _masked_frames(images, stage_path(cfg, "masks", chunk["id"]), dense_dir / "masked_frames",
                                white_balance=mesh_cfg.get("white_balance") or [])
        # Every camera -> exact pinhole view(s) from the solved lens model; the
        # ~180 deg rear fisheye becomes three ~75 deg views (dense_prep.py).
        import dense_prep
        if not (model_dir / "images.txt").exists():
            _colmap(["model_converter", "--input_path", str(model_dir),
                     "--output_path", str(model_dir), "--output_type", "TXT"])
        skip = set(mesh_cfg.get("exclude_cameras") or [])
        info = dense_prep.build(model_dir, masked, undist, max_size=int(mesh_cfg.get("undistort_max_size") or 1600),
                                exclude=skip)
        LOGGER.info("%s: dense uses %d pinhole views (%s)", chunk["id"], info["images"], ", ".join(info["views"]))
        iface = openmvs_bin("InterfaceCOLMAP")
        densify = openmvs_bin("DensifyPointCloud")
        recmesh = openmvs_bin("ReconstructMesh")
        tex = openmvs_bin("TextureMesh")
        if not all([iface, densify, recmesh, tex]):
            raise FileNotFoundError("OpenMVS tools not found. Run setup.ps1 to download them.")
        scene = dense_dir / "scene.mvs"
        dense_mvs = dense_dir / "scene_dense.mvs"
        dense_ply = dense_dir / "scene_dense.ply"
        if str(mesh_cfg.get("dense_backend") or "openmvs").lower() == "colmap":
            # GPU (CUDA) PatchMatch in COLMAP; the official OpenMVS Windows build is CPU-only.
            fused = _colmap_dense(undist, mesh_cfg)
            # InterfaceCOLMAP picks up <workspace>/fused.ply + fused.ply.vis as the dense cloud.
            if not mesh_cfg.get("dense_only"):
                run_cmd([str(iface), "-i", str(undist), "-o", str(dense_mvs),
                         "--image-folder", str(undist / "images")])
            shutil.copy2(fused, dense_ply)
        else:
            run_cmd([str(iface), "-i", str(undist), "-o", str(scene),
                     "--image-folder", str(undist / "images")])
            lvl = str(mesh_cfg.get("resolution_level", 1))
            run_cmd([str(densify), str(scene), "--resolution-level", lvl, "-w", str(dense_dir)])
        if dense_ply.exists():
            shutil.copy2(dense_ply, dense_dir / "dense.ply")
        if mesh_cfg.get("dense_only"):
            # The viewers only need dense.ply + per-view depth maps; skip the
            # OpenMVS mesh and texture (about an hour per chunk on the CPU build).
            LOGGER.info("%s: dense cloud %s (mesh.dense_only: no mesh / texture)", chunk["id"], dense_dir / "dense.ply")
            continue
        run_cmd([str(recmesh), str(dense_mvs if dense_mvs.exists() else scene),
                 "-p", str(dense_ply if dense_ply.exists() else ""),
                 "--decimate", str(mesh_cfg.get("decimate") or 0.5),
                 "-w", str(dense_dir)])
        mesh_mvs = dense_dir / "scene_dense_mesh.mvs"
        # Texture into 05_mesh
        mesh_ply = dense_dir / "scene_dense_mesh.ply"
        # -w must be the scene's folder: image paths in the .mvs are relative to it.
        tex_cmd = [str(tex), str(mesh_mvs if mesh_mvs.exists() else dense_mvs), "-w", str(dense_dir),
                   "-o", str(mesh_dir / "scene_textured.obj"), "--export-type", "obj"]
        if not mesh_mvs.exists() and mesh_ply.exists():
            tex_cmd += ["--mesh-file", str(mesh_ply)]
        run_cmd(tex_cmd)
        for item in dense_dir.glob("*.obj"):
            shutil.copy2(item, mesh_dir / item.name)
        for item in dense_dir.glob("*.mtl"):
            shutil.copy2(item, mesh_dir / item.name)
        for item in list(dense_dir.glob("*.jpg")) + list(dense_dir.glob("*.png")):
            if "texture" in item.name.lower() or item.suffix.lower() in {".jpg", ".png"}:
                try:
                    shutil.copy2(item, mesh_dir / item.name)
                except Exception:
                    pass
        LOGGER.info("%s: dense/mesh outputs in %s and %s", chunk["id"], dense_dir, mesh_dir)


# ---------------------------------------------------------------------------
# Splat
# ---------------------------------------------------------------------------

def _prepare_splat_dataset(chunk_id: str, cfg: dict) -> Path:
    images = stage_path(cfg, "frames", chunk_id)
    masks = stage_path(cfg, "masks", chunk_id)
    sparse = stage_path(cfg, "align", chunk_id)
    model_dir = sparse / "0" if (sparse / "0").exists() else sparse
    ds = stage_path(cfg, "splat", chunk_id) / "dataset"
    img_link = ds / "images"
    mask_link = ds / "masks"
    sparse_link = ds / "sparse" / "0"
    ds.mkdir(parents=True, exist_ok=True)
    sparse_link.parent.mkdir(parents=True, exist_ok=True)
    def _link(src: Path, dst: Path) -> None:
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        try:
            dst.symlink_to(src, target_is_directory=True)
        except OSError:
            if sys.platform == "win32":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=False)
            if not dst.exists():
                shutil.copytree(src, dst)
    _link(images, img_link)
    if masks.exists():
        _link(masks, mask_link)
    _link(model_dir, sparse_link)
    return ds


def _find_exported_ply(folder: Path) -> Path | None:
    cands = sorted(folder.rglob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def stage_splat(cfg: dict, chunk_id: str | None = None, force: bool = False) -> None:
    sc = cfg.get("splat") or {}
    backend_pref = str(sc.get("backend") or "auto").lower()
    steps = str(sc.get("total_steps") or 15000)
    max_splats = str(sc.get("max_splats") or 4_000_000)
    max_size = str(sc.get("max_image_size") or 1280)
    for chunk in selected_chunks(cfg, chunk_id):
        out = stage_path(cfg, "splat", chunk["id"])
        final = out / "scene.ply"
        if final.exists() and not force:
            LOGGER.info("%s: splat already exists at %s", chunk["id"], final)
            continue
        ds = _prepare_splat_dataset(chunk["id"], cfg)
        backend = backend_pref
        if backend == "auto":
            if brush_bin():
                backend = "brush"
            elif postshot_bin():
                backend = "postshot"
            elif which("ns-train"):
                backend = "nerfstudio"
            else:
                raise FileNotFoundError(
                    "No splat trainer found. Run setup.ps1 (downloads Brush) or install Postshot / Nerfstudio."
                )
        LOGGER.info("%s: training splat with %s (max %s gaussians, %s steps)", chunk["id"], backend, max_splats, steps)
        if backend == "brush":
            brush = brush_bin()
            run_cmd([str(brush), str(ds),
                     "--total-steps", steps,
                     "--max-splats", max_splats,
                     "--export-path", str(out),
                     "--export-name", "scene.ply",
                     "--export-every", steps])
        elif backend == "postshot":
            exe = postshot_bin()
            psht = out / "scene.psht"
            run_cmd([str(exe), "train",
                     "--import", str(ds / "images"), str(ds / "sparse" / "0"),
                     "--output", str(psht),
                     "--max-image-size", max_size,
                     "--export-splat", str(final)])
        elif backend == "nerfstudio":
            # splatfacto only — never splatfacto-big on 12 GB.
            run_cmd(["ns-train", "splatfacto", "--data", str(ds),
                     "--output-dir", str(out / "ns"),
                     "--max-num-iterations", steps])
            try:
                run_cmd(["ns-export", "gaussian-splat", "--load-config",
                         str(next((out / "ns").rglob("config.yml"))),
                         "--output-dir", str(out)])
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("ns-export failed (%s). Export from the Nerfstudio viewer if needed.", exc)
        else:
            raise ValueError(f"Unknown splat backend: {backend}")
        if not final.exists():
            found = _find_exported_ply(out)
            if found and found != final:
                shutil.copy2(found, final)
        if not final.exists():
            LOGGER.warning("%s: training finished but scene.ply was not found in %s", chunk["id"], out)
        else:
            LOGGER.info("%s: splat at %s", chunk["id"], final)


# ---------------------------------------------------------------------------
# Preview, export, replay
# ---------------------------------------------------------------------------

def stage_preview(cfg: dict, chunk_id: str | None = None) -> None:
    for chunk in selected_chunks(cfg, chunk_id):
        root = chunk_root(cfg, chunk["id"])
        LOGGER.info("=== %s ===", chunk["id"])
        for label, path in [
            ("Mask contact sheet", stage_path(cfg, "masks", chunk["id"]) / "contact_sheet.jpg"),
            ("Sparse model", (stage_path(cfg, "align", chunk["id"]) / "0" / "sparse.ply")),
            ("Mesh", next(iter((stage_path(cfg, "mesh", chunk["id"])).glob("*.obj")), Path("/dev/null"))),
            ("Splat", stage_path(cfg, "splat", chunk["id"]) / "scene.ply"),
        ]:
            LOGGER.info("  %s: %s%s", label, path, "" if path.exists() else "  (not yet)")
        sheet = stage_path(cfg, "masks", chunk["id"]) / "contact_sheet.jpg"
        if sheet.exists():
            open_path(sheet)
        sparse = stage_path(cfg, "align", chunk["id"])
        try:
            cmd = colmap_cmd() + ["gui", "--import_path", str(sparse / "0" if (sparse / "0").exists() else sparse)]
            LOGGER.info("Launching COLMAP GUI (close it when you are done looking).")
            subprocess.Popen(cmd)
        except Exception as exc:  # noqa: BLE001
            LOGGER.info("COLMAP GUI not opened: %s", exc)
        ply = stage_path(cfg, "splat", chunk["id"]) / "scene.ply"
        if ply.exists():
            open_path(Path("https://superspl.at/editor"))
            LOGGER.info("Open the splat in SuperSplat (https://superspl.at/editor) or use menu 11 Replay.")
        open_path(root)


def stage_export(cfg: dict, chunk_id: str | None = None) -> None:
    cameras_cfg = load_yaml(ROOT / "cameras.yaml")
    for chunk in selected_chunks(cfg, chunk_id):
        dest = stage_path(cfg, "export", chunk["id"])
        copied = []
        def _cp(src: Path, name: str | None = None):
            if src.exists() and src.is_file():
                target = dest / (name or src.name)
                shutil.copy2(src, target)
                copied.append(target.name)
        splat = stage_path(cfg, "splat", chunk["id"]) / "scene.ply"
        _cp(splat, "scene.ply")
        traj = stage_path(cfg, "align", chunk["id"]) / "0" / "trajectory.json"
        if not traj.exists():
            traj = stage_path(cfg, "align", chunk["id"]) / "trajectory.json"
        _cp(traj, "trajectory.json")
        sparse_ply = stage_path(cfg, "align", chunk["id"]) / "0" / "sparse.ply"
        _cp(sparse_ply, "sparse.ply")
        dense_ply = stage_path(cfg, "dense", chunk["id"]) / "dense.ply"
        _cp(dense_ply, "dense.ply")
        mesh_dir = stage_path(cfg, "mesh", chunk["id"])
        for item in list(mesh_dir.glob("*.obj")) + list(mesh_dir.glob("*.mtl")) + list(mesh_dir.glob("*.jpg")) + list(mesh_dir.glob("*.png")) + list(mesh_dir.glob("*.glb")):
            _cp(item)
        (dest / "README.txt").write_text(
            "Exported files for this chunk.\n"
            "- scene.ply: Gaussian splat (open in SuperSplat or the Replay viewer)\n"
            "- trajectory.json: COLMAP poses for the Replay car path\n"
            "- *.obj + textures: textured mesh, if you ran the optional dense stage\n",
            encoding="utf-8",
        )
        LOGGER.info("%s: exported %s to %s", chunk["id"], ", ".join(copied) or "nothing yet", dest)


def stage_replay(cfg: dict, chunk_id: str | None = None) -> None:
    from sync_editor import serve_folder
    for chunk in selected_chunks(cfg, chunk_id):
        dest = stage_path(cfg, "export", chunk["id"])
        replay = chunk_root(cfg, chunk["id"]) / "08_replay"
        replay.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "web" / "replay" / "index.html", replay / "index.html")
        for name in ("scene.ply", "trajectory.json", "scene.glb", "car.glb"):
            src = dest / name
            if not src.exists() and name == "scene.ply":
                src = stage_path(cfg, "splat", chunk["id"]) / "scene.ply"
            if not src.exists() and name == "trajectory.json":
                src = stage_path(cfg, "align", chunk["id"]) / "0" / "trajectory.json"
                if not src.exists():
                    src = stage_path(cfg, "align", chunk["id"]) / "trajectory.json"
            if src.exists():
                shutil.copy2(src, replay / name)
        if not (replay / "scene.ply").exists() and not (replay / "scene.glb").exists():
            LOGGER.warning("%s: no scene.ply or scene.glb to replay. Run Splat (and Export) first.", chunk["id"])
            continue
        if not (replay / "trajectory.json").exists():
            LOGGER.warning("%s: no trajectory.json — the car path will be empty. Re-run Align.", chunk["id"])
        LOGGER.info("Opening replay for %s. This is a live browser viewer, not a video render.", chunk["id"])
        serve_folder(replay, port=8766, page="index.html")
        break  # one server at a time


# ---------------------------------------------------------------------------
# Status, menu, CLI
# ---------------------------------------------------------------------------

def stage_status(cfg: dict) -> None:
    try:
        manifest = load_manifest(cfg)
    except FileNotFoundError as exc:
        LOGGER.info("%s", exc)
        return
    sync = load_sync(cfg)
    LOGGER.info("Range: in=%.2fs  out=%s", (sync.get("in_ms") or 0) / 1000,
                "—" if sync.get("out_ms") is None else f"{sync['out_ms']/1000:.2f}s")
    for chunk in manifest.get("chunks") or []:
        cid = chunk["id"]
        flags = []
        for name, marker in [
            ("frames", "01_frames"),
            ("masks", "02_masks"),
            ("align", "03_sparse"),
            ("dense", "04_dense"),
            ("mesh", "05_mesh"),
            ("splat", "06_splat"),
            ("export", "07_export"),
        ]:
            folder = work_dir(cfg) / cid / marker if (work_dir(cfg) / cid / marker).exists() else stage_path(cfg, name if name != "align" else "align", cid)
            ok = folder.exists() and any(folder.rglob("*"))
            flags.append(("OK" if ok else "—") + " " + name)
        LOGGER.info("  %s  %s  %s", cid, chunk.get("group"), "  ".join(flags))


def blender_bin() -> Path | None:
    return find_in_tools("blender.exe", "blender") or which("blender")


def stage_anim(cfg: dict, chunk_id: str | None = None, force: bool = False) -> None:
    """360 reflection maps -> Blender matchmove render -> composite over the real video."""
    import envmap
    ac = cfg.get("anim") or {}
    blender = blender_bin()
    if not blender:
        raise FileNotFoundError("Blender not found (put a portable build in tools/blender).")
    for chunk in selected_chunks(cfg, chunk_id):
        root = chunk_root(cfg, chunk["id"])
        if force or not (root / "09_env" / "car_path.json").exists():
            envmap.build(root)
        out = root / "10_anim"
        if force and out.exists():
            for f in out.glob("frame_*.png"):
                f.unlink()
        cmd = [str(blender), "-b", "-P", str(ROOT / "blender_anim.py"), "--", str(root),
               "--view", str(ac.get("view") or "plate"), "--res", str(ac.get("res") or "1448x940"),
               "--samples", str(ac.get("samples") or 24), "--fps", str(ac.get("fps") or 25),
               "--lead", str(ac.get("lead_m") or 12)]
        car_model = ac.get("car_model")
        if car_model and not Path(car_model).is_absolute():
            car_model = ROOT / car_model
        if car_model and Path(car_model).exists():
            cmd += ["--car", str(car_model), "--car-yaw", str(ac.get("car_yaw_deg") or 0)]
        elif car_model:
            LOGGER.warning("anim.car_model %s not found; using the procedural stand-in.", car_model)
        color = str(ac.get("color") or "")
        if color == "keep":
            cmd += ["--keep-paint"]
        elif color:
            cmd += ["--color", color]
        run_cmd(cmd)
        if str(ac.get("view") or "plate") == "plate":
            run_cmd([sys.executable, str(ROOT / "plate_comp.py"), str(root), "--fps", str(ac.get("fps") or 25)])
        LOGGER.info("%s: animation in %s", chunk["id"], out)


def run_stage(name: str, cfg: dict, cameras_cfg: dict, chunk_id: str | None, force: bool, explicit_mesh: bool = False) -> None:
    if name == "ingest":
        stage_ingest(cfg, cameras_cfg, force=force)
    elif name == "sync":
        stage_sync(cfg, cameras_cfg, force=force)
    elif name == "hudsync":
        stage_hudsync(cfg, cameras_cfg, force=force)
    elif name == "range":
        stage_sync(cfg, cameras_cfg, force=False)
    elif name == "frames":
        stage_frames(cfg, chunk_id, force=force)
    elif name == "masks":
        stage_masks(cfg, chunk_id, force=force)
    elif name == "align":
        stage_align(cfg, cameras_cfg, chunk_id, force=force)
    elif name == "dense":
        stage_dense(cfg, chunk_id, force=force, explicit=explicit_mesh or True)
    elif name == "splat":
        stage_splat(cfg, chunk_id, force=force)
    elif name == "preview":
        stage_preview(cfg, chunk_id)
    elif name == "export":
        stage_export(cfg, chunk_id)
    elif name == "replay":
        stage_replay(cfg, chunk_id)
    elif name == "print":
        import printable
        pc = cfg.get("print") or {}
        for chunk in selected_chunks(cfg, chunk_id):
            printable.build(chunk_root(cfg, chunk["id"]), **{k: v for k, v in pc.items() if v is not None})
    elif name == "remask":
        import dyn_mask
        for chunk in selected_chunks(cfg, chunk_id):
            root = chunk_root(cfg, chunk["id"])
            if not (root / "08_print" / "ground_frame.json").exists():
                import printable
                printable.build(root)
            dyn_mask.run(root)
            LOGGER.info("%s: masks now hide only moving road users; see 02_masks/vehicle_tracks.jpg. "
                        "Override per clip in 02_masks/vehicle_overrides.json, then re-run dense.", chunk["id"])
    elif name == "explore":
        import explore
        from sync_editor import serve_folder
        for chunk in selected_chunks(cfg, chunk_id):
            serve_folder(explore.build(chunk_root(cfg, chunk["id"])), port=8768)
    elif name == "anim":
        stage_anim(cfg, chunk_id, force=force)
    elif name == "clean":
        import clean_editor
        pc = cfg.get("print") or {}
        for chunk in selected_chunks(cfg, chunk_id):
            clean_editor.serve(chunk_root(cfg, chunk["id"]), **{k: v for k, v in pc.items() if v is not None})
    elif name == "status":
        stage_status(cfg)
    else:
        raise SystemExit(f"Unknown stage: {name}")


MENU = """
 Tesla-splat
  1  Ingest / camera map
  2  Sync (auto from HUD strip if present, then editor to check/nudge)
  H  HUD auto-sync only (no editor)
  3  Range select (same editor — set in/out)
  4  Frames
  5  Masks
  6  Align (COLMAP rig)
  7  Dense / textured mesh   (optional, off by default)
  8  Splat
  9  Preview
 10  Export
 11  Replay (interactive browser viewer)
  P  Printable solid (colored OBJ + 3MF from the dense/sparse cloud)
  E  Cleanup editor (paint delete / flatten, rebuild the print)
  M  Animation (Model Y matchmoved into the real video, real 360 reflections)
  X  Explore the 3D reconstruction in the browser
  R  Re-mask: keep parked cars, hide only moving ones (after align; then re-run dense)
  A  Run default path (1–6, 8–10; skip mesh and replay)
  S  Status
  C  Choose chunk (currently: {chunk})
  Q  Quit
"""

STAGE_BY_KEY = {
    "1": "ingest", "2": "sync", "3": "range", "4": "frames", "5": "masks",
    "6": "align", "7": "dense", "8": "splat", "9": "preview", "10": "export",
    "11": "replay", "s": "status", "h": "hudsync", "p": "print", "e": "clean", "m": "anim", "x": "explore", "r": "remask",
}


def menu_loop(cfg: dict, cameras_cfg: dict, force: bool) -> None:
    chunk_id: str | None = "all"
    while True:
        print(MENU.format(chunk=chunk_id or "all"))
        choice = input("Select: ").strip().lower()
        if choice in {"q", "quit"}:
            return
        if choice == "c":
            chunk_id = input("Chunk id (all, chunk_01, ...): ").strip() or "all"
            continue
        if choice == "a":
            sequence = ["ingest", "sync", "frames", "masks", "align", "splat", "preview", "export"]
            for name in sequence:
                print(f"\n--- {name} ---")
                try:
                    run_stage(name, cfg, cameras_cfg, chunk_id, force)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("Stage %s failed: %s", name, exc)
                    break
                if name not in {"preview", "export"} and not pause(cfg):
                    break
            continue
        name = STAGE_BY_KEY.get(choice)
        if not name:
            print("Unknown choice.")
            continue
        try:
            run_stage(name, cfg, cameras_cfg, chunk_id, force, explicit_mesh=(name == "dense"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Stage %s failed: %s", name, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="TeslaCam → textured mesh / Gaussian splat pipeline")
    parser.add_argument("stage", nargs="?", default="menu",
                        help="menu, ingest, sync, hudsync, range, remask, print, clean, anim, explore, frames, masks, align, dense, splat, preview, export, replay, status, all")
    parser.add_argument("--chunk", default="all", help="chunk_01 or all")
    parser.add_argument("--force", action="store_true", help="Redo a stage even if outputs exist")
    parser.add_argument("--no-pause", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--cameras", type=Path, default=ROOT / "cameras.yaml")
    args = parser.parse_args()
    setup_logging()
    cfg = load_yaml(args.config)
    cameras_cfg = load_yaml(args.cameras)
    if args.no_pause:
        cfg["pause_between_stages"] = False
    chunk = None if args.chunk in {"all", "*", ""} else args.chunk
    if args.stage == "menu":
        menu_loop(cfg, cameras_cfg, args.force)
        return
    if args.stage == "all":
        for name in ["ingest", "sync", "frames", "masks", "align", "splat", "export"]:
            run_stage(name, cfg, cameras_cfg, chunk, args.force)
            if name != "export" and not pause(cfg):
                break
        return
    run_stage(args.stage, cfg, cameras_cfg, chunk, args.force, explicit_mesh=(args.stage == "dense"))


if __name__ == "__main__":
    main()
