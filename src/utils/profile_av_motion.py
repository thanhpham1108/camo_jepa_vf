#!/usr/bin/env python3
"""Profile ego motion for train candidates from inspect_physical_ai_av.py, offline."""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# PhysicalAI AV's velocity is expressed in the fixed anchor frame, not the rig frame.
REQUIRED = ['timestamp', 'vx', 'vy']
OPTIONAL = ['curvature', 'ax', 'ay']
STOP_MPS = 0.5
MOVING_MPS = 2.0
CLIP_END_US = 20_000_000
READ_ERRORS = (OSError, KeyError, ValueError, TypeError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error)


def read_poses(source, *, chunk=False):
    parquet = pq.ParquetFile(source)
    columns = REQUIRED + (['clip_id'] if chunk else [])
    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f'missing pose columns: {sorted(missing)}')
    columns += [name for name in OPTIONAL if name in parquet.schema_arrow.names]
    return parquet.read(columns=columns, use_threads=False).to_pandas(ignore_metadata=True)


def summarize_poses(poses):
    poses = poses.apply(pd.to_numeric, errors='coerce').sort_values('timestamp')
    # Labels include pre-roll and future samples outside the 20 s camera interval.
    poses = poses[(poses.timestamp >= 0) & (poses.timestamp < CLIP_END_US)]
    if len(poses) < 2:
        raise ValueError('fewer than two poses in the nominal clip interval [0, 20 s)')
    if not np.isfinite(poses[REQUIRED].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError('missing or nonfinite timestamp/velocity')
    dt = np.diff(poses.timestamp.to_numpy(dtype=float)) / 1e6
    if (dt <= 0).any():
        raise ValueError('duplicate timestamps')
    speed = np.hypot(poses.vx, poses.vy)
    moving = speed >= MOVING_MPS
    result = {
        'poses': len(poses), 'pose_span_s': dt.sum(), 'max_gap_s': dt.max(),
        'median_speed_kmh': speed.median() * 3.6, 'p95_speed_kmh': speed.quantile(.95) * 3.6,
        'stopped_pose_fraction': (speed < STOP_MPS).mean(),
    }
    if 'curvature' in poses:
        curvature = poses.curvature[moving].replace([np.inf, -np.inf], np.nan)
        result['p95_abs_curvature_per_m'] = curvature.abs().quantile(.95)
    if 'ax' in poses and 'ay' in poses:
        # Tangential acceleration, excluding near-zero velocity where heading is unstable.
        accel = (poses.ax * poses.vx + poses.ay * poses.vy) / speed.where(moving)
        accel = accel.replace([np.inf, -np.inf], np.nan)
        result['p05_longitudinal_accel_mps2'] = accel.quantile(.05)
        result['p95_longitudinal_accel_mps2'] = accel.quantile(.95)
    return result


def profile_archive(path, rows, measurements, errors):
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            for row in rows.itertuples():
                try:
                    info = archive.getinfo(row.egomotion_member)
                    if info.file_size > 64 * 1024**2:
                        raise ValueError('pose member exceeds 64 MiB')
                    poses = read_poses(io.BytesIO(archive.read(info)))
                    measurements[row.clip_id] = summarize_poses(poses)
                except READ_ERRORS as exc:
                    errors[row.clip_id] = str(exc)
    else:
        poses = read_poses(path, chunk=True)
        grouped = poses.groupby(poses.clip_id.str.lower().str.strip(), sort=False)
        for clip_id in rows.clip_id:
            try:
                measurements[clip_id] = summarize_poses(grouped.get_group(clip_id))
            except READ_ERRORS as exc:
                errors[clip_id] = str(exc)


def profile_motion(output_dir, sample_size=2000, seed=42):
    """Read one uniform sample without replacement. A zero size requests all candidates."""
    output = Path(output_dir)
    root = Path(json.loads((output / 'summary.json').read_text())['root'])
    columns = ['clip_id', 'chunk', 'training_candidate', 'egomotion_path', 'egomotion_member']
    clips = pd.read_csv(output / 'clips.csv.gz', usecols=columns, dtype=str, keep_default_na=False)
    candidates = clips[clips.training_candidate.str.lower().isin(['true', '1'])].sort_values('clip_id')
    if sample_size < 0 or candidates.clip_id.duplicated().any():
        raise ValueError('need a nonnegative sample size and unique candidate IDs')
    sample = candidates
    if 0 < sample_size < len(candidates):
        sample = candidates.iloc[random.Random(seed).sample(range(len(candidates)), sample_size)]
    groups = sample.groupby('egomotion_path', sort=True)
    print(f'Motion: sampling {len(sample)}/{len(candidates)} train candidates in {len(groups)} files', flush=True)
    measurements, errors = {}, {}
    for i, (relative, rows) in enumerate(groups, 1):
        try:
            if not relative or Path(relative).is_absolute() or '..' in Path(relative).parts:
                raise ValueError('expected relative egomotion path within dataset')
            profile_archive(root / relative, rows, measurements, errors)
        except READ_ERRORS as exc:
            errors.update({cid: str(exc) for cid in rows.clip_id if cid not in measurements})
        if i % 100 == 0:
            print(f'Motion: {i}/{len(groups)} files, {len(errors)} failed clips', flush=True)
    metrics = pd.DataFrame.from_dict(measurements, orient='index', dtype=float)
    details = sample.set_index('clip_id')[['chunk', 'egomotion_path']].join(metrics)
    details['error'] = details.index.map(errors).fillna('')
    details.to_csv(output / 'motion_clips.csv.gz', index_label='clip_id')
    summary = {
        'population': 'training_candidate', 'candidates': len(candidates), 'seed': seed,
        'sampled': len(sample), 'measured': len(measurements), 'failed': len(errors),
        'sampling': 'uniform without replacement; metrics weight each measured clip equally',
        'definitions': {'speed': 'planar hypot(vx,vy)', 'stopped_below_mps': STOP_MPS,
                        'curvature_and_accel_min_speed_mps': MOVING_MPS,
                        'time': 'poses within nominal [0, 20 s), in microseconds; no camera timestamp alignment'},
        'quantiles': {},
    }
    for name, series in metrics.items():
        valid = series.dropna()
        summary['quantiles'][name] = {'n': len(valid), **{
            f'p{q}': float(valid.quantile(q / 100)) for q in (5, 25, 50, 75, 95) if len(valid)
        }}
    if measurements:
        bins = [0, 5, 20, 40, 60, 90, np.inf]
        counts = pd.cut(metrics.median_speed_kmh, bins=bins, right=False).value_counts(sort=False)
        summary['median_speed_kmh_counts'] = {str(interval): int(n) for interval, n in counts.items()}
    (output / 'motion_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Motion: measured {len(measurements)}, failed {len(errors)}. See {output / "motion_summary.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, default=Path(os.getenv('RUN_DIR', '.')) / 'physical_ai_av')
    parser.add_argument('--sample', type=int, default=2000, help='Number of train candidates, 0 for all')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    profile_motion(args.report_dir, args.sample, args.seed)
