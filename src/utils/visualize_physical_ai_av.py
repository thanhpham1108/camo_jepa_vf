#!/usr/bin/env python3
"""Inspect PhysicalAI AV test anchors and a separate sample of train clips.

Run: python3 -u src/utils/visualize_physical_ai_av.py
Only selected camera members are decoded. No training data is written.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import zlib

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


FRONT = "camera_front_wide_120fov"
CAMERAS = {FRONT: "Front wide", "camera_front_tele_30fov": "Front tele",
           "camera_cross_left_120fov": "Left", "camera_cross_right_120fov": "Right"}
SOURCES = {"camera": ".zip", "trimmed_clips": ".trimmed.zip",
           "extra_test_clips": ".partial.zip", "multicam_clips": ".partial.zip"}
ERRORS = (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile,
          zlib.error, cv2.error)
STEP = 100_000  # 10 Hz display grid, in microseconds
OFFSETS = np.arange(-30, 65) * STEP
ANCHOR = int(np.searchsorted(OFFSETS, 0))


def table(path):
    # A frame_index can also be encoded as a RangeIndex in Parquet metadata.
    frame = pq.read_table(path, use_threads=False).to_pandas()
    return frame.reset_index() if frame.index.name in ("clip_id", "frame_index", "timestamp") else frame


def indexed(path):
    frame = table(path)
    if frame.clip_id.isna().any() or not frame.clip_id.is_unique:
        raise ValueError(f"Missing or duplicate clip ID in {path}")
    return frame.set_index("clip_id")


def catalogue(root):
    clips = indexed(root / "clip_index.parquet")
    clips["aligned"] = indexed(root / "splits/alpamayo_aligned.parquet")["split"]
    clips["local"] = indexed(root / "split_manifest.parquet")["split"]
    challenge = indexed(root / "splits/challenging_scenarios.parquet")
    events = challenge.rename(columns={"t0": "t0_us"}).explode("t0_us").reset_index()
    events = events[["clip_id", "t0_us", "split"]].join(clips, on="clip_id")
    valid = events.clip_is_valid.eq(True) & events.chunk.notna()
    valid &= events["split"].eq("test") & events.aligned.eq("test")
    valid &= events.t0_us.between(0, 20_000_000)
    events["eligible"] = valid.fillna(False)
    # The official challenge remains test even if the mount has a conflicting label.
    train = clips.clip_is_valid.eq(True) & clips.aligned.eq("train") & clips.local.eq("train")
    train &= ~clips.index.isin(challenge.index) & clips.chunk.notna()
    deleted = root / "deleted_train_clips.parquet"
    if deleted.exists():
        train &= ~clips.index.isin(indexed(deleted).index)
    return events, clips[train].reset_index()


def read_member(archive, name, max_mib):
    info = archive.getinfo(name)
    if not 0 < info.file_size <= max_mib * 1024**2:
        raise ValueError(f"Invalid size for {name}")
    return archive.read(info)


def motion(root, clip_id, chunk):
    path = root / "labels/egomotion" / f"egomotion.chunk_{chunk:04d}.zip"
    with zipfile.ZipFile(path) as archive:
        return read_motion(archive, clip_id)


def read_motion(archive, clip_id):
    """Reuse a chunk handle when profiling the full mount."""
    poses = table(io.BytesIO(read_member(archive, f"{clip_id}.egomotion.parquet", 32)))
    cols = ["timestamp", "x", "y", "qx", "qy", "qz", "qw", "vx", "vy", "ax", "ay", "az", "curvature"]
    t, x, y, qx, qy, qz, qw, vx, vy, ax, ay, az, curvature = poses[cols].to_numpy(dtype=float).T
    if len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Invalid egomotion timestamps")
    # Local forward axis in the fixed anchor frame, using the rig orientation.
    norm2 = qx**2 + qy**2 + qz**2 + qw**2
    if not np.allclose(norm2, 1, atol=.02):
        raise ValueError("Invalid quaternion")
    fx = 1 - 2 * (qy**2 + qz**2) / norm2
    fy = 2 * (qx*qy + qw*qz) / norm2
    fz = 2 * (qx*qz - qw*qy) / norm2
    yaw = np.degrees(np.unwrap(np.arctan2(fy, fx)))
    return t, (x, y, np.hypot(vx, vy), yaw, ax*fx + ay*fy + az*fz, curvature)


def window(poses, center):
    t, values = poses
    times = center + OFFSETS
    k = np.searchsorted(t, times).clip(1, len(t)-1)
    inside = (times >= max(0, t[0])) & (times <= min(20_000_000, t[-1]))
    if not inside[ANCHOR] or inside.sum() < 11 or ((t[k] - t[k-1])[inside] > 200_000).any():
        raise ValueError("Insufficient egomotion coverage or gap >200 ms")
    x, y, speed, yaw, accel, curvature = (np.interp(times[inside], t, v) for v in values)
    if not np.isfinite([x, y, speed, yaw, accel]).all():
        raise ValueError("Nonfinite egomotion")
    metrics, rate = motion_metrics(speed, yaw, curvature, accel)
    metrics.update(motion_start_s=times[inside][0] / 1e6, motion_end_s=times[inside][-1] / 1e6)
    return metrics, (OFFSETS[inside] / 1e6, x, y, speed, rate, accel)


def motion_metrics(speed, yaw, curvature, accel):
    """Measure a contiguous 10 Hz trace. Yaw is unwrapped in degrees."""
    rate = np.gradient(yaw, .1)
    moving = speed >= 2
    bends = abs(curvature[moving & np.isfinite(curvature)])
    # Net heading change over a continuous 2 s of motion, avoiding wrap at +/-180 degrees.
    turns = abs(yaw[20:] - yaw[:-20])
    if turns.size:
        turns = turns[np.lib.stride_tricks.sliding_window_view(moving, 21).all(axis=1)]
    metrics = {
        "yaw_p95_deg_s": np.percentile(abs(rate[moving]), 95) if moving.sum() >= 5 else np.nan,
        "max_heading_change_2s_deg": turns.max() if turns.size else np.nan,
        "abs_curvature_p95_per_m": np.percentile(bends, 95) if bends.size >= 5 else np.nan,
        "speed_drop_1s_mps": max(0., float(np.max(speed[:-10] - speed[10:]))),
        "min_forward_accel_mps2": accel.min(),
    }
    return metrics, rate


def score_events(root, events):
    events["motion_error"] = ""
    for name in ("yaw_p95_deg_s", "max_heading_change_2s_deg", "abs_curvature_p95_per_m",
                 "speed_drop_1s_mps", "min_forward_accel_mps2", "motion_start_s", "motion_end_s"):
        events[name] = np.nan
    groups = events[events.eligible].groupby("clip_id", sort=False)
    for n, (cid, rows) in enumerate(groups, 1):
        if n == 1 or n % 100 == 0:
            print(f"Scoring egomotion {n}/{len(groups)}")
        try:
            poses = motion(root, cid, int(rows.chunk.iloc[0]))
        except ERRORS as exc:
            events.loc[rows.index, "motion_error"] = str(exc)
            continue
        for i, anchor in rows.t0_us.items():
            try:
                metrics, _ = window(poses, int(anchor))
                events.loc[i, list(metrics)] = list(metrics.values())
            except ERRORS as exc:
                events.at[i, "motion_error"] = str(exc)


def camera_frames(root, cid, chunk, camera, times, tmp):
    """Read only the requested UUID. Match each view independently on the clip clock."""
    stem = f"{cid}.{camera}"
    failures = []
    for folder, suffix in SOURCES.items():
        path = root / folder / camera / f"{camera}.chunk_{chunk:04d}{suffix}"
        if not path.is_file():
            continue
        try:
            with zipfile.ZipFile(path) as archive:
                if stem + ".mp4" not in archive.NameToInfo:
                    continue
                stamps = table(io.BytesIO(read_member(archive, stem + ".timestamps.parquet", 8)))
                stamps = stamps.sort_values("frame_index")
                ts = stamps.timestamp.to_numpy(dtype=np.int64)
                if (len(ts) < 2 or not np.array_equal(stamps.frame_index, np.arange(len(ts)))
                        or (np.diff(ts) <= 0).any()):
                    raise ValueError("Invalid frame indices or clock")
                # Preserve negative pre-roll timestamps. Never shift by the first frame.
                right = np.searchsorted(ts, times).clip(1, len(ts)-1)
                indices = np.where(times-ts[right-1] <= ts[right]-times, right-1, right)
                delta = abs(ts[indices] - times)
                if delta[ANCHOR] > 55_000:
                    raise ValueError("No synchronized anchor frame")
                video = tmp / f"{camera}.mp4"
                video.write_bytes(read_member(archive, stem + ".mp4", 256))
            cap = cv2.VideoCapture(str(video))
            try:
                if not cap.isOpened():
                    raise ValueError("Could not open MP4")
                size = (960, 540) if camera == FRONT else (480, 270)
                wanted = set(indices[delta <= 55_000])
                images = {}
                for idx in range(max(wanted)+1):
                    if not cap.grab():
                        raise ValueError(f"MP4 truncated at frame {idx}")
                    if idx in wanted:
                        ok, image = cap.retrieve()
                        if not ok:
                            raise ValueError(f"Could not decode frame {idx}")
                        images[idx] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                frames = [images[i] if d <= 55_000 else None for i, d in zip(indices, delta)]
                info = {"archive": str(path.relative_to(root)), "frame_time_us": int(ts[indices[ANCHOR]]),
                        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
                        "timestamps": len(ts), "matched": int((delta <= 55_000).sum()),
                        "duration_s": float((ts[-1]-ts[0])/1e6),
                        "max_abs_offset_us": int(delta[delta <= 55_000].max())}
                return frames, info
            finally:
                cap.release()
        except ERRORS as exc:
            failures.append(f"{folder}: {exc}")
    raise ValueError("; ".join(failures) or "No matching camera MP4")


def motion_plot(path, data, label):
    from matplotlib.figure import Figure

    time, x, y, speed, yaw_rate, accel = data
    fig = Figure(figsize=(10, 5), layout="constrained")
    axes = fig.subplot_mosaic("AB;AC;AD", width_ratios=(2, 3))
    ax = axes["A"]
    ax.plot(x, y, color="#147871")
    ax.scatter(x[0], y[0], label="Start", color="#147871")
    if 0 in time:
        ax.scatter(x[time == 0], y[time == 0], label=label, color="#cc5431")
    ax.set(xlabel="Anchor x (m)", ylabel="Anchor y (m)", title="Ego path")
    ax.axis("equal")
    ax.legend()
    for key, values, units in zip("BCD", [speed*3.6, yaw_rate, accel],
                                  ["Speed (km/h)", "Yaw rate (°/s)", "Forward (m/s²)"]):
        ax = axes[key]
        ax.plot(time, values, color="#147871")
        # Keep round-off from looking like a maneuver on nearly constant traces.
        if np.ptp(values) < .2:
            ax.set_ylim(values.min() - .1, values.max() + .1)
        ax.axvline(0, color="#cc5431", linestyle="--")
        ax.grid(alpha=.25)
        ax.set_ylabel(units)
    axes["D"].set_xlabel(f"Seconds from {label}")
    fig.savefig(path, dpi=110)


def flow_preview(frames):
    # Lightweight inspection only. Phase 1 uses FlowFormer++ on its own image grid.
    pair = frames[ANCHOR-1:ANCHOR+1]
    if pair[0] is None:
        return None
    a, b = [cv2.cvtColor(cv2.resize(img, (480, 270)), cv2.COLOR_BGR2GRAY) for img in pair]
    flow = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.stack([angle/2, np.full_like(angle, 255), np.minimum(255, magnitude*32)], axis=2)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return np.hstack([cv2.resize(pair[1], (480, 270)), rgb])


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot save {path}")


def render(tmp, views, label, center, group):
    front = views[FRONT]
    visible = [i for i, f in enumerate(front) if f is not None]
    if len(visible) < 11 or len(visible) != visible[-1]-visible[0]+1:
        raise ValueError("Front window too short or has missing frames")
    height = 540 + (180 if len(views) > 1 else 0) + 44
    raw = tmp / "preview.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, height))
    if not writer.isOpened():
        raise ValueError("OpenCV mp4v encoder unavailable")
    try:
        for i in visible:
            canvas = np.full((height, 960, 3), (34, 26, 19), np.uint8)
            canvas[44:584] = front[i]
            if len(views) > 1:
                for j, name in enumerate(("camera_cross_left_120fov", "camera_front_tele_30fov",
                                          "camera_cross_right_120fov")):
                    tile = canvas[584:, j*320:(j+1)*320]
                    ok = name in views and views[name][i] is not None
                    if ok:
                        tile[:] = cv2.resize(views[name][i], (320, 180))
                    cv2.rectangle(tile, (0, 0), (160, 24), (34, 26, 19), -1)
                    cv2.putText(tile, CAMERAS[name] + ("" if ok else "  n/a"), (8, 17),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
            color = (88, 201, 255) if abs(i - ANCHOR) <= 2 else (225, 236, 232)
            text = f"{group}     {label} = {center/1e6:.3f}s     relative {OFFSETS[i]/1e6:+.1f}s"
            cv2.putText(canvas, text, (15, 29), cv2.FONT_HERSHEY_SIMPLEX, .69, color, 2, cv2.LINE_AA)
            if i == ANCHOR:
                save_image(tmp / "poster.jpg", canvas)
            writer.write(canvas)
    finally:
        writer.release()
    # Prefer H.264 for browser playback. OpenCV mp4v is a standalone fallback.
    codec = "mp4v"
    if shutil.which("ffmpeg"):
        h264 = tmp / "h264.mp4"
        result = subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(raw),
                                 "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
                                 "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                 str(h264)], capture_output=True)
        if result.returncode == 0:
            h264.replace(raw)
            codec = "h264"
    check = cv2.VideoCapture(str(raw))
    try:
        if not check.read()[0] or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(visible):
            raise ValueError("Invalid output video")
    finally:
        check.release()
    return {"codec": codec, "preview_frames": len(visible),
            "anchor_in_preview_s": (ANCHOR-visible[0]) / 10}


def preview(root, out, row, group, number):
    cid, chunk = row.clip_id, int(row.chunk)
    regular = group == "train_sample"
    center = 6_000_000 if regular else int(row.t0_us)
    if regular and hasattr(row, "start_us") and not row.start_us <= center <= row.end_us:
        center = int((row.start_us + row.end_us) / 2)
    label = "sample" if regular else "t0"
    record = {"clip_id": cid, "t0_us": "" if regular else center, "center_us": center,
              "group": group, "aligned": row.aligned, "local": row.local}
    stem = f"{number:02d}_{group}"
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        views, sources, missing = {}, {}, {}
        for camera in CAMERAS:
            try:
                views[camera], sources[camera] = camera_frames(root, cid, chunk, camera,
                                                                center+OFFSETS, tmp)
            except ERRORS as exc:
                if camera == FRONT:
                    raise
                missing[camera] = str(exc)
        record.update(render(tmp, views, label, center, group))
        record.update(cameras=len(views), frame_time_us=sources[FRONT]["frame_time_us"],
                      camera_info=json.dumps(sources), unavailable_views=json.dumps(missing))
        flow = flow_preview(views[FRONT])
        if flow is not None:
            save_image(tmp / "flow.jpg", flow)
        try:
            metrics, data = window(motion(root, cid, chunk), center)
            record.update(metrics)
        except ERRORS as exc:
            record["motion_error"] = str(exc)
        else:
            motion_plot(tmp / "motion.png", data, label)
        for key, file in [("video", "preview.mp4"), ("poster", "poster.jpg"),
                          ("flow", "flow.jpg"), ("motion", "motion.png")]:
            if (tmp / file).is_file():
                record[key] = f"{stem}_{file}"
                shutil.copyfile(tmp / file, out / record[key])
    return record


def challenge_order(events, seed):
    """Alternate sustained turns, speed drops, high curvature and random anchors."""
    pool = events[events.eligible]
    orders = []
    for group, name in [("turn_rank", "max_heading_change_2s_deg"),
                        ("speed_drop_rank", "speed_drop_1s_mps"),
                        ("curve_rank", "abs_curvature_p95_per_m")]:
        orders.append((group, pool[pool[name] > 0].sort_values(name, ascending=False)))
    orders.append(("challenge_sample", pool.sample(frac=1, random_state=seed)))
    remaining = [(group, iter(rows.itertuples())) for group, rows in orders]
    seen = set()
    while remaining:
        group, rows = remaining.pop(0)
        for row in rows:
            if row.clip_id not in seen:
                seen.add(row.clip_id)
                yield group, row
                remaining.append((group, rows))
                break


def gallery(out, records):
    parts = ["""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PhysicalAI AV · Visual inspection</title>
<style>body{margin:3em auto;background:#101b23;color:#dde8ed;font:16px/1.5 system-ui;
max-width:1060px;padding:0 3%}article{padding:1.2em 0;border-top:1px solid #365066}
video,img{width:100%;border-radius:8px}a{color:#72dcc6}h2{color:#f6c379}
p{overflow-wrap:anywhere}summary{cursor:pointer;margin:.7em 0}</style>
<h1>PhysicalAI AV · Xem mẫu</h1>
<p>Các mốc t0 thuộc tập test. Xếp hạng theo góc đổi hướng trong 2 giây, độ cong hoặc mức giảm tốc trong 1 giây
chỉ giúp chọn cảnh để xem. Cần xem video để xác nhận tình huống.
Mẫu train dùng giây thứ 6 hoặc giữa đoạn ngắn làm mốc tham chiếu riêng.</p>
<p><a href="events.csv">Tất cả mốc test</a> · <a href="previews.csv">Thông số video</a>
 · <a href="summary.json">Tổng hợp</a></p>"""]
    titles = {"turn_rank": "Đổi hướng trong 2 giây", "curve_rank": "Độ cong quỹ đạo",
              "speed_drop_rank": "Giảm tốc trong 1 giây",
              "challenge_sample": "Mẫu thử thách", "train_sample": "Mẫu train"}
    for i, r in enumerate(records, 1):
        title = titles[r["group"]]
        stats = " · ".join(f"{value:.2f} {unit}" for key, unit in [
            ("max_heading_change_2s_deg", "° trong 2 s"), ("abs_curvature_p95_per_m", "m⁻¹ (P95)"),
            ("speed_drop_1s_mps", "m/s giảm trong 1 s")]
            if np.isfinite(value := r.get(key, np.nan)))
        parts.append(f"""<article><h2>{i:02d} · {title} · {r['cameras']} camera</h2>
<p>{stats}</p>
<p>{html.escape(str(r['clip_id']))} · {r['aligned']} · Mốc ở giây {r['anchor_in_preview_s']:.1f}
trong video · <a href="{r['video']}">Mở MP4</a></p>
<video controls preload="none" poster="{r['poster']}" src="{r['video']}"></video>""")
        if "motion" in r:
            parts.append(f'<details><summary>Quỹ đạo, tốc độ, tốc độ quay và gia tốc</summary>'
                         f'<img loading="lazy" src="{r["motion"]}"></details>')
        if "flow" in r:
            parts.append(f'<details><summary>Optical flow minh hoạ (Farnebäck, hai ảnh gần mốc, '
                         f'màu thể hiện hướng, độ sáng thể hiện độ lớn)</summary>'
                         f'<img loading="lazy" src="{r["flow"]}"></details>')
        parts.append("</article>")
    (out / "index.html").write_text("\n".join(parts) + "</html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/dataset/PhysicalAI"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.environ.get("RUN_DIR", ".")) / "physical_ai_visual_inspection")
    parser.add_argument("--count", type=int, default=16, help="Number of distinct test clips")
    parser.add_argument("--regular", type=int, default=4, help="Additional random train clips")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output_dir.resolve()
    if args.count < 1 or args.regular < 0 or args.seed < 0:
        parser.error("Need --count >= 1, --regular >= 0, --seed >= 0")
    if root == out or root in out.parents:
        parser.error("Output must be outside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Use an empty output directory: {out}")
    cv2.setNumThreads(2)
    print(f"Reading {root} -> {out}")
    events, train = catalogue(root)
    print(f"Challenge: {events.clip_id.nunique()} clips, {len(events)} anchors")
    score_events(root, events)
    events.to_csv(out / "events.csv", index=False)
    return export_previews(root, out, events, train, args.count, args.regular, args.seed)


def export_previews(root, out, events, train, count, regular, seed):
    records, errors = [], []

    def collect(candidates, count):
        if count == 0:
            return 0
        done = 0
        for attempt, (group, row) in enumerate(candidates, 1):
            try:
                record = preview(root, out, row, group, len(records)+1)
            except ERRORS as exc:
                errors.append({"clip_id": row.clip_id, "group": group, "error": str(exc)})
                if attempt <= 5 or attempt % 25 == 0:
                    print(f"Skipped {row.clip_id}: {exc}")
            else:
                records.append(record)
                done += 1
                print(f"Saved {record['video']} ({record['cameras']} cameras)")
            if done >= count or attempt >= max(100, 10*count):
                break
        return done

    test_count = collect(challenge_order(events, seed), count)
    sample = train.sample(n=min(len(train), max(100, 10*regular)), random_state=seed)
    train_count = collect((("train_sample", r) for r in sample.itertuples()), regular)
    summary = {
        "root": str(root), "seed": seed, "requested": {"challenge": count, "train": regular},
        "challenge_clips": int(events.clip_id.nunique()), "anchors": len(events),
        "eligible_anchors": int(events.eligible.sum()),
        "local_train_conflicts": int(events.loc[events.local == "train", "clip_id"].nunique()),
        "scored_anchors": int(events.speed_drop_1s_mps.count()),
        "challenge_previews": test_count, "train_previews": train_count,
        "four_camera_previews": sum(r["cameras"] == 4 for r in records),
        "window": "[-3, +6.4] s from t0, clipped to camera coverage. Train center = 6 s or short clip midpoint.",
        "selection": "Alternate max absolute heading change in 2 s, max planar speed drop in 1 s, "
                     "P95 absolute curvature, shuffled challenge anchors. Heading, yaw and curvature "
                     "use speed >=2 m/s. One preview per clip. No incident labels.",
        "flow": "Farneback at 480x270, 0.1 s nominal spacing, brightness saturates at 8 pixels.",
        "failed_attempts": errors,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    frame = pd.DataFrame(records) if records else pd.DataFrame(columns=["clip_id", "t0_us", "video"])
    frame.to_csv(out / "previews.csv", index=False)
    gallery(out, records)
    print(f"Saved {test_count}/{count} challenge and {train_count}/{regular} train previews, "
          f"{len(errors)} failed attempts. Open {out / 'index.html'}")
    return summary


if __name__ == "__main__":
    if not main()["challenge_previews"]:
        raise SystemExit("No challenge preview available. Check split labels, archives and OpenCV.")
