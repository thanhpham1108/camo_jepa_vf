#!/usr/bin/env python3
"""One offline PhysicalAI audit. Run python3 -u src/utils/analyze_physical_ai_av.py.

Scans the mounted camera ZIP directories, never extracts the dataset. Use
--flow-sample all to decode every eligible train video, or 0 to skip that stage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from . import visualize_physical_ai_av as vis
else:
    import visualize_physical_ai_av as vis


FRONT = vis.FRONT
ERRORS = vis.ERRORS + (AttributeError, IndexError, OverflowError)
METRICS = ["speed_mean_kmh", "speed_p95_kmh", "stopped_fraction", "yaw_p95_deg_s",
           "max_heading_change_2s_deg", "abs_curvature_p95_per_m", "speed_drop_1s_mps",
           "min_forward_accel_mps2", "max_forward_accel_mps2", "distance_m"]
FLOW = ["flow_median_px", "flow_p95_px", "moving_pixel_fraction", "brightness", "sharpness"]
COLLECTION = ["country", "hour_of_day", "month", "platform_class", "radar_config"]


def metadata(root, out, notes):
    clips = vis.indexed(root / "clip_index.parquet")
    if not pd.api.types.is_bool_dtype(clips.clip_is_valid):
        raise ValueError("Expected boolean clip_is_valid")
    if clips.chunk.isna().any() or not pd.api.types.is_integer_dtype(clips.chunk):
        raise ValueError("Invalid clip_index chunk")
    manifest = vis.indexed(root / "split_manifest.parquet")
    aligned = vis.indexed(root / "splits/alpamayo_aligned.parquet")
    challenge = vis.indexed(root / "splits/challenging_scenarios.parquet")
    clips["aligned"] = aligned["split"].astype("string").str.strip().str.lower()
    clips["local"] = manifest["split"].astype("string").str.strip().str.lower()
    clips["in_manifest"] = clips.index.isin(manifest.index)
    clips["challenge"] = clips.index.isin(challenge.index)
    clips["deleted"] = False
    deleted = root / "deleted_train_clips.parquet"
    if deleted.exists():
        clips["deleted"] = clips.index.isin(vis.indexed(deleted).index)
    else:
        notes.append("Không có deleted_train_clips.parquet để đối chiếu.")
    for label, frame in [("manifest", manifest), ("aligned", aligned), ("challenge", challenge)]:
        extra = frame.index.difference(clips.index)
        if len(extra):
            notes.append(f"{label} ngoài clip_index: {len(extra)}")
            pd.Series(extra, name="clip_id").to_csv(out / f"{label}_outside_index.csv", index=False)
    clips = clips.join(manifest.drop(columns="split").add_prefix("manifest_"))
    events = challenge[["split", "t0"]].explode("t0").dropna(subset=["t0"])
    events = events.rename(columns={"t0": "t0_us"}).reset_index()
    events = events[["clip_id", "t0_us", "split"]].join(clips[["chunk", "clip_is_valid", "aligned", "local"]],
                                                       on="clip_id")
    events["eligible"] = (events.clip_is_valid.eq(True) & events.aligned.eq("test")
                          & events.split.eq("test") & events.t0_us.between(0, 20_000_000)).fillna(False)
    clips["anchors"] = events.groupby("clip_id").t0_us.count().reindex(clips.index, fill_value=0)
    for name, fields in [("metadata/data_collection", COLLECTION), ("splits/default", ["split"])]:
        path = root / f"{name}.parquet"
        if path.exists():
            frame = vis.indexed(path)
            clips = clips.join(frame.reindex(columns=fields).rename(columns={"split": "legacy_split"}))
        else:
            notes.append(f"Thiếu {name}.parquet")
    reasons = root / "reasoning/ood_reasoning.parquet"
    if reasons.exists():
        df = vis.table(reasons)
        clips["reasoning_rows"] = df.groupby("clip_id").size().reindex(clips.index, fill_value=0)
        df.groupby(["split", "event_cluster"], dropna=False).size().rename("rows").to_csv(out / "reasoning.csv")
    else:
        notes.append("Thiếu ood_reasoning.parquet")
    return clips, events


def navigation(root, clips, out, notes):
    path = root / "navigation/navigation.parquet"
    if not path.exists():
        notes.append("Thiếu navigation.parquet")
        return
    counts, instructions = Counter(), Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=["clip_id", "nav_text"]):
        frame = batch.to_pandas(ignore_metadata=True)
        counts.update(frame.clip_id.value_counts().to_dict())
        instructions.update(frame.nav_text.value_counts().to_dict())
    clips["navigation_rows"] = pd.Series(counts).reindex(clips.index, fill_value=0)
    pd.Series(instructions, name="instruction_rows").sort_values(ascending=False).to_csv(
        out / "navigation.csv", index_label="instruction")


def archive_index(root, notes):
    files = {}
    for folder in vis.SOURCES:
        for camera in vis.CAMERAS:
            for path in sorted((root / folder / camera).glob("*.zip")):
                m = re.fullmatch(re.escape(camera) + r"\.chunk_(\d+)(?:\.partial|\.trimmed)?\.zip", path.name)
                if m:
                    files.setdefault(int(m[1]), []).append((camera, path))
                else:
                    notes.append(f"ZIP ngoài quy ước {path.relative_to(root)}")
    return files


def timestamps(z, cid):
    df = vis.table(io.BytesIO(vis.read_member(z, f"{cid}.{FRONT}.timestamps.parquet", 8)))
    df = df.sort_values("frame_index")
    ts = df.timestamp.to_numpy(dtype=np.int64)
    if (len(ts) < 2 or not np.array_equal(df.frame_index, np.arange(len(ts)))
            or df.timestamp.isna().any() or np.any(np.diff(ts) <= 0)):
        raise ValueError("invalid_camera_clock")
    return ts


def grid(ts):
    # Nearest real camera frames at 10 Hz on the common clock. Keep pre-roll for matching.
    ticks = np.arange(max(0, int(ts[0])), min(20_000_000, int(ts[-1])+1), vis.STEP)
    right = np.searchsorted(ts, ticks).clip(1, len(ts)-1)
    idx = np.where(ticks-ts[right-1] <= ts[right]-ticks, right-1, right)
    if len(idx) < 16:
        raise ValueError("under_16_frames")
    if (np.diff(idx) <= 0).any() or abs(ts[idx]-ticks).max() > 50_000:
        raise ValueError("camera_gap")
    return ticks, idx


def trajectory(poses, ticks):
    t, values = poses
    if ticks[0] < t[0] or ticks[-1] > t[-1]:
        raise ValueError("pose_clock_mismatch")
    k = np.searchsorted(t, ticks).clip(1, len(t)-1)
    if (t[k]-t[k-1]).max() > 200_000:
        raise ValueError("pose_gap")
    x, y, speed, yaw, accel, curvature = [np.interp(ticks, t, v) for v in values]
    if not np.isfinite([x, y, speed, yaw, accel]).all():
        raise ValueError("nonfinite_pose")
    metrics, _ = vis.motion_metrics(speed, yaw, curvature, accel)
    return dict(metrics, speed_mean_kmh=speed.mean()*3.6, speed_p95_kmh=np.percentile(speed, 95)*3.6,
                stopped_fraction=(speed < .5).mean(), max_forward_accel_mps2=accel.max(),
                distance_m=np.hypot(np.diff(x), np.diff(y)).sum())


def scan_chunk(root, chunk, ids, archives, hints):
    rows, issues, grids = {}, [], {}
    for camera, path in archives:
        relative = path.relative_to(root).as_posix()
        try:
            with ZipFile(path) as z:
                suffix = f".{camera}.mp4"
                names = {m.filename for m in z.infolist() if m.file_size and not (m.flag_bits & 1)}
                for name in sorted(names):
                    if not name.endswith(suffix):
                        continue
                    cid = name[:-len(suffix)]
                    if cid not in ids:
                        issues.append((relative, cid, "outside_index_or_wrong_chunk"))
                        continue
                    row = rows.setdefault(cid, {})
                    if camera == FRONT:
                        row["front_copies"] = row.get("front_copies", 0)+1
                        row.setdefault("front_bytes", z.getinfo(name).file_size)
                    if f"{cid}.{camera}.timestamps.parquet" not in names:
                        issues.append((relative, cid, "missing_timestamps"))
                        continue
                    if camera != FRONT:
                        row[camera] = relative
                        continue
                    if cid in grids and relative != hints.get(cid):
                        continue
                    try:
                        ts = timestamps(z, cid)
                        times = ts[(ts >= 0) & (ts < 20_000_000)]
                        if cid not in grids and len(times) > 1:
                            row["span_s"] = (times[-1]-times[0])/1e6
                        ticks, _ = grid(ts)
                        grids[cid] = ticks
                        row.update(front_zip=relative, source=path.relative_to(root).parts[0],
                                   front_bytes=z.getinfo(name).file_size,
                                   start_us=ticks[0], end_us=ticks[-1],
                                   span_s=(times[-1]-times[0])/1e6, frames=len(ts),
                                   fps=1e6/np.median(np.diff(ts)), windows_16=len(ticks)-15,
                                   camera_gap_ms=np.diff(ts).max()/1000)
                    except ERRORS as exc:
                        issues.append((relative, cid, str(exc)))
        except ERRORS as exc:
            issues.append((relative, "", str(exc)))
    if grids:
        ego = f"labels/egomotion/egomotion.chunk_{chunk:04d}.zip"
        try:
            with ZipFile(root / ego) as z:
                for cid, ticks in grids.items():
                    try:
                        rows[cid].update(trajectory(vis.read_motion(z, cid), ticks), ego_zip=ego)
                    except ERRORS as exc:
                        issues.append((ego, cid, str(exc)))
        except ERRORS as exc:
            issues.append((ego, "", str(exc)))
    # Calibration exists independently of the locally selected video subset.
    if not ids:
        return rows, issues
    calibration = [("camera_intrinsics", "camera_name"), ("sensor_extrinsics", "sensor_name"),
                   ("vehicle_dimensions", None)]
    for kind, field in calibration:
        path = root / "calibration" / kind / f"{kind}.chunk_{chunk:04d}.parquet"
        try:
            columns = ["clip_id", field] if field else ["clip_id"]
            frame = pq.read_table(path, columns=columns, use_threads=False).to_pandas(ignore_metadata=True)
            if field:
                frame = frame[frame[field] == FRONT]
            present = set(frame.clip_id)
            for cid in ids:
                rows.setdefault(cid, {})[kind] = cid in present
        except ERRORS as exc:
            issues.append((path.relative_to(root).as_posix(), "", str(exc)))
    return rows, issues


def scan(root, clips, out, workers, notes):
    archives = archive_index(root, notes)
    ids = clips.groupby("chunk").groups
    hints = {}
    if "manifest_cam_zip" in clips:
        for cid, path in clips.manifest_cam_zip.dropna().items():
            hints[cid] = str(path).removeprefix(str(root)+"/").removeprefix("./")

    def process(chunk):
        return scan_chunk(root, chunk, set(ids.get(chunk, ())), archives.get(chunk, ()), hints)

    rows, issues = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = sorted(set(archives).union(ids))
        for i, (part, errors) in enumerate(pool.map(process, chunks), 1):
            rows.update(part)
            issues.extend(errors)
            if i == 1 or i % 100 == 0:
                print(f"Camera + pose + calibration {i}/{len(chunks)} chunks, {len(issues)} issues")
    pd.DataFrame(issues, columns=["path", "clip_id", "error"]).to_csv(out / "issues.csv.gz", index=False)
    fields = ["front_copies", "front_zip", "ego_zip", "source", "frames", "fps", "windows_16",
              "front_bytes", "start_us", "end_us",
              "span_s", "camera_gap_ms", "camera_intrinsics", "sensor_extrinsics", "vehicle_dimensions",
              *list(vis.CAMERAS)[1:], *METRICS]
    data = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=fields)
    clips = clips.join(data)
    clips["has_video"] = clips.front_copies.notna()
    for name in ("camera_intrinsics", "sensor_extrinsics", "vehicle_dimensions"):
        clips[name] = clips[name].astype("boolean")
    clips["has_4cam"] = clips.front_zip.notna() & clips[list(vis.CAMERAS)[1:]].notna().all(axis=1)
    clips["pose_ok"] = clips.ego_zip.notna()
    clips["split_conflict"] = clips.local.eq("train").fillna(False) & ~clips.aligned.eq("train").fillna(False)
    checks = {
        "invalid": ~clips.clip_is_valid.eq(True).fillna(False),
        "official_holdout_or_missing": ~clips.aligned.eq("train").fillna(False),
        "local_holdout_or_missing": ~clips.local.eq("train").fillna(False),
        "deleted": clips.deleted, "challenge": clips.challenge,
        "missing_mp4": ~clips.has_video, "invalid_camera": clips.front_zip.isna(),
        "invalid_egomotion": ~clips.pose_ok,
    }
    if "manifest_chunk" in clips:
        checks["manifest_chunk_mismatch"] = ~clips.manifest_chunk.eq(clips.chunk).fillna(False)
    if "manifest_challenging" in clips:
        checks["manifest_challenging"] = clips.manifest_challenging.eq(True).fillna(False)
    if "manifest_n_t0" in clips:
        checks["manifest_anchor"] = clips.manifest_n_t0.gt(0).fillna(False)
    clips["selection"] = np.select([s.to_numpy(dtype=bool) for s in checks.values()],
                                    list(checks), default="candidate")
    clips["training_candidate"] = clips.selection.eq("candidate")
    if issues:
        notes.append(f"{len(issues)} vấn đề file hoặc đồng bộ, xem issues.csv.gz.")
    return clips


def measure_video(root, cid, relative):
    """Decode a complete sampled movie, measure up to 12 evenly spaced frame pairs."""
    with ZipFile(root / relative) as z:
        ts = timestamps(z, cid)
        _, indices = grid(ts)
        movie = vis.read_member(z, f"{cid}.{FRONT}.mp4", 256)
    starts = np.unique(np.linspace(0, len(indices)-2, 12, dtype=int))
    wanted = set(indices[starts]) | set(indices[starts+1])
    frames = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "front.mp4"
        path.write_bytes(movie)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("cannot_open_video")
            width, height = (int(cap.get(i)) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            for i in range(len(ts)):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"decode_failure_at_{i}")
                if i in wanted:
                    h, w = image.shape[:2]
                    side = min(h, w)
                    x, y = (w-side)//2, (h-side)//2
                    square = cv2.resize(image[y:y+side, x:x+side], (256, 256), interpolation=cv2.INTER_AREA)
                    frames[i] = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
            if cap.grab():
                raise ValueError("more_frames_than_timestamps")
        finally:
            cap.release()
    magnitudes = []
    for j in starts:
        a, b = frames[indices[j]], frames[indices[j+1]]
        flow = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
        magnitudes.append(np.hypot(flow[..., 0], flow[..., 1]))
    mag = np.stack(magnitudes)
    if not np.isfinite(mag).all():
        raise ValueError("nonfinite_flow")
    return dict(width=width, height=height, pairs=len(starts), flow_median_px=np.median(mag),
                flow_p95_px=np.percentile(mag, 95), moving_pixel_fraction=(mag > 1).mean(),
                brightness=np.mean(list(frames.values())),
                sharpness=np.mean([cv2.Laplacian(f, cv2.CV_64F).var() for f in frames.values()]))


def flow_analysis(root, clips, out, args):
    pool = clips.loc[clips.training_candidate, "front_zip"]
    if args.flow_sample != "all":
        pool = pool.sample(n=min(int(args.flow_sample), len(pool)), random_state=args.seed)
    results = []
    for i, (cid, path) in enumerate(pool.sort_values().items(), 1):
        if i == 1 or i % 25 == 0:
            print(f"Decoding and optical flow {i}/{len(pool)}")
        try:
            result = measure_video(root, cid, path)
        except ERRORS as exc:
            result = {"error": str(exc)}
        results.append(dict(clip_id=cid, **result))
    stats = pd.DataFrame(results, columns=["clip_id", "width", "height", "pairs", *FLOW, "error"])
    stats.to_csv(out / "flow.csv.gz", index=False)
    clips["video_check"] = "unverified"
    clips.loc[stats.loc[stats.error.isna(), "clip_id"], "video_check"] = "passed"
    failed = stats.loc[stats.error.notna(), "clip_id"]
    clips.loc[failed, "video_check"] = "failed"
    clips.loc[failed, "training_candidate"] = False
    clips.loc[failed, "selection"] = "video_or_flow_error"
    return stats


def populations(clips):
    return {"catalogue": clips, "manifest": clips[clips.in_manifest],
            "local_video": clips[clips.has_video], "challenge": clips[clips.challenge],
            "test_video": clips[clips.aligned.eq("test") & clips.has_video],
            "train_candidates": clips[clips.training_candidate]}


def distributions(root, clips, flow, events, out, notes):
    groups = populations(clips)
    cats = [*COLLECTION, "aligned", "local", "source", "selection", "legacy_split", "video_check",
            "has_4cam", "manifest_has_4cam", "manifest_source", "manifest_own", "manifest_coc",
            "manifest_challenging", "manifest_nurec", "motion_group"]
    categories, metrics, coverage = [], [], []
    presence = root / "metadata/feature_presence.parquet"
    features = vis.indexed(presence) if presence.exists() else None
    if features is None:
        notes.append("Thiếu feature_presence.parquet")
    for group, df in groups.items():
        for col in cats:
            if col in df:
                for value, n in df[col].astype("string").fillna("unknown").value_counts().items():
                    categories.append((group, col, value, n, len(df), 100*n/len(df)))
        if features is not None:
            available = features.reindex(df.index)
            for col in available:
                coverage.append((group, col, len(df), available[col].notna().sum(), available[col].eq(True).sum()))
    for group, df in [*groups.items(), ("flow_sample", flow), ("challenge_anchors", events)]:
        for name in [*METRICS, *FLOW, "fps", "span_s", "camera_gap_ms", "windows_16"]:
            if name not in df:
                continue
            values = df[name].dropna().astype(float)
            if len(values):
                metrics.append((group, name, len(values), len(df), values.mean(),
                                *values.quantile([0, .05, .25, .5, .75, .95, .99, 1])))
    pd.DataFrame(categories, columns=["population", "field", "value", "clips", "total", "percent"]).to_csv(
        out / "distributions.csv", index=False)
    pd.DataFrame(metrics, columns=["population", "metric", "n", "total", "mean", "min", "p05",
                                   "p25", "median", "p75", "p95", "p99", "max"]).to_csv(
        out / "quantiles.csv", index=False)
    pd.DataFrame(coverage, columns=["population", "feature", "clips", "known", "reported_present"]).to_csv(
        out / "feature_presence.csv", index=False)
    pd.crosstab(clips.aligned.fillna("missing"), clips.local.fillna("missing")).to_csv(out / "splits.csv")
    per_source = clips.groupby(["aligned", "local", "source"], dropna=False)
    per_source.agg(clips=("chunk", "size"), videos=("has_video", "sum"), four_camera=("has_4cam", "sum"),
                   candidate=("training_candidate", "sum"), hours=("span_s", lambda v: v.sum()/3600)
                   ).to_csv(out / "sources.csv")


def charts(clips, flow, out):
    from matplotlib.figure import Figure

    train = clips[clips.training_candidate]
    fig = Figure(figsize=(14, 10), layout="constrained")
    axes = fig.subplots(3, 3).flat
    for name, title in [("country", "Top 10 countries"), ("hour_of_day", "Hour of day"),
                        ("month", "Month")]:
        ax = next(axes)
        ax.set_title(title)
        if name in train:
            counts = train[name].value_counts()
            if name == "country":
                counts = counts.head(10).sort_values()
                ax.barh(counts.index.astype(str), counts, color="#126c78")
            else:
                counts = counts.sort_index()
                ax.bar(counts.index.astype(float), counts, color="#126c78")
    for col, title in [("speed_mean_kmh", "Mean speed (km/h)"), ("max_heading_change_2s_deg", "Turn in 2 s (°)"),
                       ("speed_drop_1s_mps", "Speed drop over 1 s (m/s)"),
                       ("abs_curvature_p95_per_m", "P95 absolute curvature (1/m)"),
                       ("stopped_fraction", "Stopped fraction"), ("flow_p95_px", "Sampled flow P95 (px)")]:
        ax = next(axes)
        values = (flow if col in FLOW else train)[col].dropna().astype(float)
        ax.set_title(f"{title} · n={len(values):,}")
        if len(values):
            ax.hist(values, bins=30, color="#c85631" if col in FLOW else "#126c78")
    fig.suptitle(f"PhysicalAI AV   /   Train candidates   /   {len(train):,} clips", fontsize=17)
    fig.savefig(out / "distribution.png", dpi=135)


def report(clips, events, flow, out, notes, args, previews):
    totals = {}
    for group, df in populations(clips).items():
        counts = dict(clips=len(df), video=int(df.has_video.sum()), measured=int(df.span_s.count()),
                      hours=round(float(df.span_s.sum()/3600), 4), synchronized=int(df.pose_ok.sum()),
                      four_camera=int(df.has_4cam.sum()), windows_16=int(df.loc[df.pose_ok, "windows_16"].sum()))
        counts["front_video_gib"] = round(float(df.front_bytes.sum()/1024**3), 3)
        for name in ["camera_intrinsics", "sensor_extrinsics", "vehicle_dimensions"]:
            counts[name] = int(df[name].sum())
            counts[name+"_unknown"] = int(df[name].isna().sum())
        for name in ["navigation_rows", "reasoning_rows"]:
            if name in df:
                counts[name] = int(df[name].fillna(0).astype(bool).sum())
        totals[group] = counts
    info = dict(root=str(args.root), seed=args.seed, populations=totals, warnings=notes,
                anchors=len(events), scored_anchors=int(events.speed_drop_1s_mps.count()),
                split_conflicts=int(clips.split_conflict.sum()), deleted_in_manifest=int((clips.deleted & clips.in_manifest).sum()),
                duplicates=int((clips.front_copies > 1).sum()), selection=clips.selection.value_counts().to_dict(),
                flow_requested=args.flow_sample, flow_attempted=len(flow), flow_passed=int(flow.error.isna().sum()),
                previews=previews)
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines = ["# PhysicalAI AV · Báo cáo dữ liệu", "",
             "| Nhóm | Clip | MP4 trước | Đo được thời gian | Giờ | Khớp pose | 4 camera | Cửa sổ 16 frame |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, values in totals.items():
        lines.append(f"| {group} | " + " | ".join(f"{n:,}" for n in list(values.values())[:7]) + " |")
    lines += ["", "Các nhóm có thể giao nhau. Mỗi nhóm đếm một lần theo clip_id trong clip_index.",
              "Số giờ cộng khoảng từ timestamp đầu tới cuối trong [0, 20 s) của camera trước. "
              "Khoảng này có thể bao gồm khoảng trống. 4 camera yêu cầu đủ cặp MP4 và timestamp trong ZIP, "
              "chưa xác nhận đồng bộ cả bốn luồng. Cửa sổ ước tính theo lưới 10 Hz, stride 1, tối thiểu 16 frame.",
              "", "![Phân phối train](distribution.png)", "", "## Chọn dữ liệu train", "",
              "Cần clip hợp lệ, train trong cả Alpamayo và manifest hiện hành, không thuộc danh sách đã xóa "
              "hoặc thử thách, có video trước và egomotion khớp thời gian. Loại các mẫu giải mã hoặc tính flow lỗi. "
              "Cột video_check ghi rõ clip nào chưa giải mã. Các nhóm chuyển động chỉ là gợi ý để xem, "
              "không phải nhãn tai nạn. Danh sách đề xuất nằm trong train_candidates.csv.gz.",
              "", f"- Có {info['split_conflicts']:,} clip gắn train nội bộ nhưng khác train chính thức hoặc thiếu split.",
              f"- Có {info['duplicates']:,} clip xuất hiện ở nhiều ZIP trước. "
              f"Có {info['deleted_in_manifest']:,} ID vừa nằm trong manifest vừa nằm trong danh sách xóa.",
              f"- Có {len(events):,} mốc thử thách, đo được chuyển động tại {info['scored_anchors']:,} mốc.",
              f"- Optical flow thành công trên {info['flow_passed']:,}/{len(flow):,} mẫu. "
              "Farnebäck tính trên ảnh cắt giữa 256×256, tối đa 12 cặp cách nhau khoảng 0,1 giây mỗi clip. "
              "Flow bao gồm chuyển động của camera. Không suy rộng tỷ lệ từ mẫu này cho toàn tập.",
              "", "## Tệp đối chiếu", "",
              "- distributions.csv và quantiles.csv ghi số mẫu và phân phối theo nhóm.",
              "- clips.csv.gz ghi từng ID, ZIP, split, nguồn, trạng thái, thông số chuyển động và lý do loại đầu tiên.",
              "- events.csv ghi từng mốc test. flow.csv.gz ghi độ dịch chuyển pixel, độ sáng và độ nét trên mẫu.",
              "- sources.csv và splits.csv đối chiếu các nguồn. issues.csv.gz liệt kê lỗi trong quá trình đọc.",
              "- feature_presence.csv ghi thông tin do metadata khai báo. summary.json đếm calibration theo "
              "toàn bộ ID từng nhóm, kể cả khi thiếu video. Trường *_unknown đếm ID chưa kiểm tra được do "
              "thiếu file hoặc lỗi đọc. Intrinsics và extrinsics xét camera trước góc rộng.",
              "- navigation.csv đếm dòng chỉ dẫn và reasoning.csv đếm dòng theo nhóm sự kiện nếu có dữ liệu."]
    train = clips.loc[clips.training_candidate]
    lines += ["", "## Phân phối trong nhóm train", "",
              "| Đại lượng | Số clip đo được | P05 | Trung vị | P95 |", "|---|---:|---:|---:|---:|"]
    for metric in METRICS + FLOW:
        values = (flow if metric in FLOW else train)[metric].dropna().astype(float)
        if len(values):
            quantiles = " | ".join(f"{q:.4g}" for q in values.quantile([.05, .5, .95]))
            lines.append(f"| {metric} | {len(values):,} | {quantiles} |")
    lines += ["", "Mỗi clip có trọng số như nhau. Chỉ số góc quay và độ cong xét khi xe chạy từ 2 m/s. "
              "Tỷ lệ dừng tính dưới 0,5 m/s. Các cờ high_* chọn giá trị dương từ phân vị 90 của nhóm train "
              "trở lên, có thể chồng nhau nếu cùng clip. motion_group ưu tiên đổi hướng, độ cong, giảm tốc rồi dừng.",
              "", "### Đặc điểm thu thập", ""]
    for name in COLLECTION:
        if name in train and len(train):
            common = train[name].value_counts().head(5)
            lines.append(f"- {name} · " + ", ".join(f"{key} ({n:,}, {n/len(train):.1%})"
                                                   for key, n in common.items()))
    lines += ["", "### Kiểm tra lựa chọn", ""]
    for reason, n in info["selection"].items():
        lines.append(f"- {reason} · {n:,} clip")
    if previews:
        lines += ["", "[Xem video và quỹ đạo](previews/index.html)"]
    if notes:
        lines += ["", "## Điểm cần kiểm tra", "", *["- "+note for note in notes]]
    (out / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(totals["train_candidates"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/dataset/PhysicalAI"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.environ.get("RUN_DIR", ".")) / "physical_ai_analysis")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent camera/pose chunk readers")
    parser.add_argument("--flow-sample", default="500", help="Random train videos, 0 to skip, all for every candidate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output_dir.resolve()
    if args.flow_sample != "all" and not args.flow_sample.isdecimal():
        parser.error("--flow-sample must be a nonnegative integer or all")
    if args.workers < 1 or not 0 <= args.seed < 2**32:
        parser.error("Need positive workers and a 32-bit unsigned seed")
    if root == out or root in out.parents:
        parser.error("Use an output directory outside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Use an empty directory to avoid mixing runs: {out}")
    cv2.setNumThreads(2)
    print(f"PhysicalAI AV {root} -> {out}")
    notes = []
    clips, events = metadata(root, out, notes)
    print(f"Catalogue {len(clips)} clips. Reading navigation and challenge anchors")
    navigation(root, clips, out, notes)
    vis.score_events(root, events)
    events.to_csv(out / "events.csv", index=False)
    clips = scan(root, clips, out, args.workers, notes)
    print(f"Found {clips.has_video.sum()} video IDs and {clips.training_candidate.sum()} train candidates")
    flow = flow_analysis(root, clips, out, args)
    if flow.error.notna().any():
        notes.append(f"Có {flow.error.notna().sum()} video lỗi khi kiểm tra flow, xem flow.csv.gz.")
    # Relative upper deciles in the train pool, not fixed safety or maneuver labels.
    clips["motion_group"] = "unmeasured"
    clips.loc[clips.pose_ok, "motion_group"] = "other"
    for key, name in [("stopped_fraction", "stopped"), ("speed_drop_1s_mps", "deceleration"),
                      ("abs_curvature_p95_per_m", "curve"), ("max_heading_change_2s_deg", "turn")]:
        values = clips.loc[clips.training_candidate, key].dropna().astype(float)
        cutoff = values.quantile(.90)
        clips["high_"+name] = clips.training_candidate & clips[key].gt(0) & clips[key].ge(cutoff)
        clips.loc[clips["high_"+name], "motion_group"] = name
    compression = {"method": "gzip", "compresslevel": 1}
    clips.to_csv(out / "clips.csv.gz", compression=compression)
    train = clips[clips.training_candidate]
    train.to_csv(out / "train_candidates.csv.gz", compression=compression)
    print("Writing distributions and charts")
    distributions(root, clips, flow, events, out, notes)
    charts(clips, flow, out)
    previews = None
    if not args.no_previews:
        folder = out / "previews"
        folder.mkdir()
        events.to_csv(folder / "events.csv", index=False)
        previews = vis.export_previews(root, folder, events, train.reset_index(), 16, 4, args.seed)
        if previews["challenge_previews"] < 16 or previews["train_previews"] < 4:
            notes.append("Thiếu một số video xem trước. Xem previews/summary.json.")
    if train.empty:
        notes.append("Không có ứng viên train. Kiểm tra split, ZIP và timestamp.")
    report(clips, events, flow, out, notes, args, previews)
    print(f"Open {out / 'report.md'}")
    for note in notes[:15]:
        print(f"WARNING {note}")


if __name__ == "__main__":
    main()
