"""Build colored initial Gaussians from drive-1 LiDAR and train_front images.

Run from code/ (CPU only; requires numpy and Pillow):
    python part4/prepare_lidar_init.py --data /path/to/part4_robot --out /path/to/init.npz

--scans may point to a separate scans.npz, or a directory containing scans.npz.
Only train_front images are opened. No COLMAP or GPU is required.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


# EDIT THIS for Google Drive, or pass --data on the command line.
DEFAULT_DATA = "/content/drive/MyDrive/gs-mini-project/data/part4_robot"
# Optional separate LiDAR location. None means <data>/lidar/scans.npz.
DEFAULT_SCANS = None


def color_scan(xyz, frame, root, cell_size, depth_tolerance):
    """Return point indices and colors, using a coarse sparse depth buffer.

    This rejects farther returns in each image cell, but sparse LiDAR cannot
    completely detect occlusion or remove moving objects.
    """
    with Image.open(root / frame["file"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    K = np.asarray(frame["K"], dtype=np.float64).copy()
    K[0] *= w / frame["w"]
    K[1] *= h / frame["h"]
    w2c = np.linalg.inv(np.asarray(frame["c2w"], dtype=np.float64))
    camera = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    ids = np.flatnonzero(camera[:, 2] > 0.1)
    projected = camera[ids] @ K.T
    uv = projected[:, :2] / projected[:, 2:3]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    ids, uv = ids[inside], uv[inside].astype(np.int64)
    z = camera[ids, 2]
    cols = (w + cell_size - 1) // cell_size
    rows = (h + cell_size - 1) // cell_size
    cells = (uv[:, 1] // cell_size) * cols + uv[:, 0] // cell_size
    nearest = np.full(rows * cols, np.inf)
    np.minimum.at(nearest, cells, z)
    valid = z <= nearest[cells] + depth_tolerance
    mask_path = root / "masks" / (Path(frame["file"]).stem + ".png")
    if mask_path.exists():
        with Image.open(mask_path) as im:
            mask = np.asarray(im.convert("L").resize((w, h), Image.Resampling.NEAREST))
        valid &= mask[uv[:, 1], uv[:, 0]] > 127
    return ids[valid], rgb[uv[valid, 1], uv[valid, 0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA, help="scene directory containing cameras.json, images/, masks/")
    ap.add_argument("--scans", default=DEFAULT_SCANS, help="scans.npz file or its parent directory")
    ap.add_argument("--out", required=True, help="output initialization .npz")
    ap.add_argument("--voxel-size", type=float, default=0.08, help="world-space voxel size in meters")
    ap.add_argument("--max-points", type=int, default=300000)
    ap.add_argument("--frames-per-scan", type=int, default=3, help="try this many nearest training images")
    ap.add_argument("--max-time-gap", type=float, default=0.5, help="maximum scan/image time difference in seconds")
    ap.add_argument("--min-range", type=float, default=0.5)
    ap.add_argument("--max-range", type=float, default=80.0)
    ap.add_argument("--visibility-cell", type=int, default=2, help="depth-buffer cell width in pixels")
    ap.add_argument("--depth-tolerance", type=float, default=0.15, help="visibility tolerance in meters")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if (a.voxel_size <= 0 or a.max_points <= 0 or a.frames_per_scan <= 0
            or a.visibility_cell <= 0 or a.max_time_gap < 0 or a.depth_tolerance < 0
            or not 0 <= a.min_range < a.max_range):
        ap.error("sizes/counts must be positive, tolerances nonnegative, and 0 <= min-range < max-range")
    root = Path(a.data).expanduser()
    scans_path = Path(a.scans).expanduser() if a.scans else root / "lidar" / "scans.npz"
    if scans_path.is_dir():
        scans_path = scans_path / "scans.npz"
    out = Path(a.out).expanduser()
    if out.suffix != ".npz":
        ap.error("--out must end in .npz")
    with open(root / "cameras.json") as f:
        meta = json.load(f)
    frames = [meta["frames"][i] for i in meta["splits"]["train_front"]]
    if not frames or any("time" not in f for f in frames):
        ap.error("train_front must contain frames with timestamps")
    times = np.asarray([f["time"] for f in frames], dtype=np.float64)
    with np.load(scans_path, allow_pickle=False) as scans:
        points = scans["points"]
        scan_ids = scans["scan_id"].reshape(-1)
        transforms = scans["world_T_lidar"]
        scan_times = scans["scan_time"].reshape(-1)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(scan_ids):
        ap.error("expected points [N,3] and scan_id [N]")
    if transforms.shape != (len(scan_times), 4, 4):
        ap.error("expected world_T_lidar [number of scans,4,4]")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(scan_times)):
        ap.error("timestamps must be finite")
    if not np.all(np.isfinite(transforms)):
        ap.error("LiDAR transforms must be finite")
    if np.any((scan_ids < 0) | (scan_ids >= len(scan_times)) | (scan_ids != np.floor(scan_ids))):
        ap.error("scan_id must contain valid zero-based scan indices")
    # Sort once rather than repeatedly scanning the full point array.
    order = np.argsort(scan_ids, kind="stable")
    boundaries = np.searchsorted(scan_ids[order], np.arange(len(scan_times) + 1))
    voxels = {}
    colored_count = 0
    for k, timestamp in enumerate(scan_times):
        local = points[order[boundaries[k]:boundaries[k + 1]]]
        ranges = np.linalg.norm(local, axis=1)
        local = local[np.isfinite(local).all(axis=1) & (ranges >= a.min_range) & (ranges <= a.max_range)]
        T = transforms[k]
        world = local @ T[:3, :3].T + T[:3, 3]
        colors = np.zeros((len(world), 3), dtype=np.uint8)
        colored = np.zeros(len(world), dtype=bool)
        candidates = np.argsort(np.abs(times - timestamp))[:a.frames_per_scan]
        for j in candidates:
            if abs(times[j] - timestamp) > a.max_time_gap:
                continue
            ids, rgb = color_scan(world, frames[j], root, a.visibility_cell, a.depth_tolerance)
            fresh = ~colored[ids]
            colors[ids[fresh]] = rgb[fresh]
            colored[ids] = True
        xyz, rgb = world[colored], colors[colored]
        colored_count += len(xyz)
        keys = np.floor(xyz / a.voxel_size).astype(np.int64)
        # Keep one actual observed point per voxel (avoid averaging surfaces).
        _, first = np.unique(keys, axis=0, return_index=True)
        for idx in first:
            key = tuple(keys[idx])
            if key not in voxels:
                voxels[key] = (xyz[idx].astype(np.float32), rgb[idx].copy())
        print(f"scan {k + 1}/{len(scan_times)}: colored {len(xyz):,}; unique voxels {len(voxels):,}", flush=True)
    if not voxels:
        raise SystemExit("No colored points: check paths, timestamps, camera transforms, and time/range limits.")
    values = list(voxels.values())
    if len(values) > a.max_points:
        selected = np.random.default_rng(a.seed).choice(len(values), a.max_points, replace=False)
        values = [values[i] for i in selected]
    xyz = np.stack([v[0] for v in values]).astype(np.float32)
    rgb = np.stack([v[1] for v in values]).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, xyz=xyz, rgb=rgb)
    # Keep preprocessing settings beside the artifact for the report.
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(dict(vars(a), resolved_scans=str(scans_path), colored_observations=colored_count,
                       unique_voxels=len(voxels), saved_points=len(xyz)), f, indent=2)
    print(f"Saved {len(xyz):,} points to {out} (xyz float32, rgb uint8)")


if __name__ == "__main__":
    main()
