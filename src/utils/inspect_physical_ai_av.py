#!/usr/bin/env python3
"""Inventory a mounted NVIDIA PhysicalAI-Autonomous-Vehicles dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


DEFAULT_CAMERA = "camera_front_wide_120fov"
CLIP_INDEX = "clip_index.parquet"
MOUNT = Path("/dataset/PhysicalAI")
MANIFEST = "split_manifest.parquet"
DELETED = "deleted_train_clips.parquet"
SPLITS = ("splits/alpamayo_aligned.parquet", "splits/default.parquet")
COLLECTION = "metadata/data_collection.parquet"
PRESENCE = ("metadata/feature_presence.parquet", "metadata/sensor_presence.parquet")
CHUNK_FILE = re.compile(r"\.chunk[_-](\d+)\.(zip|parquet)$", re.IGNORECASE)
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
DISCOVERY_SKIP = {
    "blobs", "camera", "labels", "lidar", "metadata", "radar", "refs", "splits",
}
DISCOVERY_DEPTH = 6
DISCOVERY_DIRS = 512
DISCOVERY_ENTRIES = 12_000
DISCOVERY_PREVIEW = 40
FILES = ("summary.json", "inventory.json", "distributions.csv", "clips.csv.gz",
         "motion_summary.json", "motion_clips.csv.gz")
ALIASES = {
    "clip_id": ("clip_uuid", "uuid"),
    "chunk": ("chunk_id", "chunk_index"),
    "clip_is_valid": ("is_valid", "valid"),
    "split": ("dataset_split", "split_name", "subset"),
    "country": ("country_code", "collect_country", "collection_country"),
    "month": ("collection_month", "capture_month"),
    "time_of_day": ("timeofday", "time_of_day_category", "day_or_night"),
}
PERCENT_POPULATIONS = ("catalogue", "local_available", "training_candidate")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def discover(start, inventory):
    discovery = inventory["discovery"] = {
        "search_root": str(start), "directories_seen": 0, "entries_seen": 0,
        "top_level_preview": [], "candidates": [], "errors": [], "limited": False,
    }
    if (start / CLIP_INDEX).is_file():
        discovery["candidates"].append(str(start))
        return start.resolve()

    preferred = deque([(start, 0)])
    other_paths = deque()
    visited = set()
    candidates = set()
    while preferred or other_paths:
        if (len(visited) >= DISCOVERY_DIRS
                or discovery["entries_seen"] >= DISCOVERY_ENTRIES):
            discovery["limited"] = True
            break
        path, depth = (preferred or other_paths).popleft()
        try:
            resolved = path.resolve()
            if resolved in visited:
                continue
            visited.add(resolved)
            discovery["directories_seen"] += 1
            if (path / CLIP_INDEX).is_file():
                candidates.add(resolved)
                continue
            if depth >= DISCOVERY_DEPTH:
                continue
            with os.scandir(path) as entries:
                for entry in entries:
                    if discovery["entries_seen"] >= DISCOVERY_ENTRIES:
                        discovery["limited"] = True
                        break
                    discovery["entries_seen"] += 1
                    name = entry.name.lower()
                    if depth == 0 and len(discovery["top_level_preview"]) < DISCOVERY_PREVIEW:
                        kind = ("symlink" if entry.is_symlink()
                                else "directory" if entry.is_dir(follow_symlinks=False)
                                else "file")
                        discovery["top_level_preview"].append({"name": entry.name, "type": kind})
                    if name in DISCOVERY_SKIP or (name.startswith(".") and name != ".cache"):
                        continue
                    # Follow shallow mount aliases and named dataset links.
                    dataset_alias = "physicalai" in re.sub(r"[^a-z0-9]", "", name)
                    known = dataset_alias or name in (".cache", "huggingface", "hub", "snapshots")
                    if entry.is_symlink() and depth > 0 and not known:
                        continue
                    if entry.is_dir():
                        queue = preferred if known or path.name == "snapshots" else other_paths
                        queue.append((Path(entry.path), depth + 1))
        except (OSError, RuntimeError) as error:
            if len(discovery["errors"]) < 10:
                discovery["errors"].append(f"{path}: {error}")
    discovery["candidates"] = sorted(map(str, candidates))
    if len(candidates) == 1:
        return candidates.pop()
    return None


def pick_column(columns, name):
    normalized = {str(column).strip().lower().replace("-", "_"): column for column in columns}
    return next((normalized[alias] for alias in (name, *ALIASES[name]) if alias in normalized), None)


def clip_id(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if UUID.fullmatch(value):
        return value.lower()
    return value or None


def chunk_id(value):
    if isinstance(value, str):
        value = value.strip()
        return int(value) if value.isascii() and value.isdigit() else None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 and number == value and type(value).__name__ not in ("bool", "bool_") else None


def boolean(value):
    value = str(value).lower().strip()
    if value in ("true", "yes", "1", "1.0"):
        return True
    if value in ("false", "no", "0", "0.0"):
        return False
    return None


def read_table(root, relative, pd, inventory, issues):
    path = root / relative
    record = inventory["tables"][relative] = {"exists": path.is_file()}
    if not record["exists"]:
        return None
    try:
        record["bytes"] = path.stat().st_size
        frame = pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError, TypeError, OverflowError) as error:
        record["error"] = str(error)
        issues.append(f"Could not read {relative}: {error}")
        return None
    record["rows"] = len(frame)
    record["columns"] = [str(column) for column in frame.columns]
    record["index_names"] = [str(name) for name in frame.index.names]
    identifier = pick_column(frame.columns, "clip_id")
    if identifier is not None:
        ids = frame.pop(identifier)
    else:
        identifier = pick_column([name for name in frame.index.names if name is not None], "clip_id")
        if identifier is None:
            issues.append(f"{relative} has no named clip ID column or index.")
            return None
        ids = frame.index.get_level_values(identifier)
    frame.index = pd.Index(map(clip_id, ids), name="clip_id")
    missing = frame.index.isna()
    duplicate = frame.index.duplicated(keep=False) & ~missing
    record["missing_clip_id_rows"] = int(missing.sum())
    record["duplicate_clip_id_rows"] = int(duplicate.sum())
    if relative == DELETED:
        return frame.loc[~missing & ~frame.index.duplicated()]
    if relative == CLIP_INDEX:
        if duplicate.any():
            issues.append(f"{relative} has duplicate clip IDs. Their rows are ineligible for training.")
            frame.index = frame.index.where(~duplicate)
    else:
        frame = frame.loc[~(missing | duplicate)]
        if duplicate.any():
            issues.append(f"{relative} has duplicate clip IDs. Their metadata was skipped.")
    return frame


def add_metadata(clips, frame, pd, prefix="", reserved=()):
    if frame is None:
        return
    aligned = frame.reindex(clips.index)
    for column in aligned.columns:
        series = aligned[column]
        if pd.api.types.is_object_dtype(series):
            # Nested values are preserved in their source parquet tables.
            if any(isinstance(value, (dict, list, tuple, set))
                   or getattr(value, "ndim", 0) for value in series.dropna()):
                continue
        output_name = f"{prefix}{column}"
        while output_name in clips or output_name in reserved:
            output_name = f"metadata__{output_name}"
        clips[output_name] = series


def split_values(root, source, clips, pd, inventory, issues):
    legacy = pick_column(source.columns, "split")
    for relative in SPLITS:
        frame = read_table(root, relative, pd, inventory, issues)
        if not inventory["tables"][relative]["exists"]:
            continue
        if frame is not None and (name := pick_column(frame.columns, "split")) is not None:
            clips["split"] = frame[name].reindex(clips.index)
        else:
            issues.append(f"{relative} did not supply usable split labels.")
        return relative
    if legacy is not None:
        clips["split"] = source[legacy]
        return CLIP_INDEX
    issues.append("No split assignments were found. Training candidates require a known train split.")
    return None


def local_policy(root, clips, pd, summary, inventory):
    """Intersect official training eligibility with the mount's current controls."""
    issues = summary["issues"]
    allowed = pd.Series(True, index=clips.index)
    for filename in (MANIFEST, DELETED):
        frame = read_table(root, filename, pd, inventory, issues)
        record = inventory["tables"][filename]
        if not record["exists"]:
            continue
        if frame is None or (filename == DELETED and record["missing_clip_id_rows"]):
            issues.append(f"Cannot verify {filename}. Training selection disabled.")
            allowed[:] = False
            continue
        record["outside_index"] = int((~frame.index.isin(clips.index)).sum())
        if filename == DELETED:
            clips["deleted_train"] = clips.index.isin(frame.index)
            allowed &= ~clips["deleted_train"]
            continue
        column = pick_column(frame.columns, "split")
        if column is None:
            issues.append(f"No recognized split in {MANIFEST}. Training selection disabled.")
            allowed[:] = False
            continue
        labels = frame[column].astype("string").str.strip().str.lower()
        clips["manifest_split"] = labels.reindex(clips.index)
        record["split_counts"] = labels.fillna("[missing]").value_counts().to_dict()
        record["unassigned_index_rows"] = int(clips["manifest_split"].isna().sum())
        allowed &= clips["manifest_split"].isin(("train", "training"))
    summary["local_policy_excluded_rows"] = int((~allowed).sum())
    return allowed


def archive_specs(root, camera, inventory, issues):
    locations = (
        ("camera", root / "camera" / camera, camera, {"zip"}),
        ("egomotion_offline", root / "labels" / "egomotion.offline", "egomotion.offline",
         {"zip", "parquet"}),
        ("egomotion", root / "labels" / "egomotion", "egomotion", {"zip", "parquet"}),
    )
    for group, directory, basename, extensions in locations:
        location = inventory["asset_directories"][group] = {
            "path": directory.relative_to(root).as_posix(), "exists": directory.is_dir(),
        }
        if not location["exists"]:
            continue
        try:
            for path in sorted(directory.iterdir()):
                match = CHUNK_FILE.fullmatch(path.name[len(basename):])
                if not path.name.startswith(basename) or match is None:
                    continue
                chunk, extension = match.groups()
                if extension.lower() in extensions:
                    yield group, int(chunk), extension.lower(), path
        except OSError as error:
            location["error"] = str(error)
            issues.append(f"Could not list {directory}: {error}")


def zip_members(path, camera, group, counts):
    if group == "camera":
        suffixes = (
            (f".{camera}.mp4", "camera_mp4_local"),
            (f".{camera}.timestamps.parquet", "camera_timestamps_local"),
        )
    else:
        suffixes = (
            (".egomotion.offline.parquet", "egomotion_local"),
            (".egomotion.parquet", "egomotion_local"),
            (".parquet", "egomotion_local"),
        )
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            counts["members"] += 1
            basename = PurePosixPath(entry.filename).name
            for suffix, component in suffixes:
                if not basename.endswith(suffix):
                    continue
                if entry.file_size <= 0 or entry.compress_size <= 0:
                    counts["empty_members"] += 1
                elif entry.flag_bits & 1:
                    counts["encrypted_members"] += 1
                else:
                    yield clip_id(basename[:-len(suffix)]), component, entry.filename
                break


def parquet_members(path, pq, counts):
    parquet = pq.ParquetFile(path)
    identifier = pick_column(parquet.schema_arrow.names, "clip_id")
    if identifier is None:
        metadata = parquet.schema_arrow.pandas_metadata or {}
        for column in metadata.get("columns", []):
            if column.get("name") == "clip_id":
                identifier = column.get("field_name")
                break
    if identifier is None or identifier not in parquet.schema_arrow.names:
        raise ValueError("No clip ID column in egomotion parquet")
    for batch in parquet.iter_batches(columns=[identifier], batch_size=65536):
        counts["rows"] += batch.num_rows
        for value in batch.column(0).unique().to_pylist():
            yield clip_id(value), "egomotion_local", None


def scan_assets(root, camera, known_chunks, pq, inventory, issues):
    videos, timestamps, motion = set(), set(), {}
    components = {"camera_mp4_local": videos, "camera_timestamps_local": timestamps}
    chunks_seen = {"camera": set(), "egomotion": set()}
    for group, chunk, extension, path in archive_specs(root, camera, inventory, issues):
        relative = path.relative_to(root).as_posix()
        record = {"path": relative, "group": group, "chunk": chunk}
        inventory["archives"].append(record)
        counts = Counter()
        # Stage matches per file in case a parquet scan fails after one batch.
        matched = {}
        try:
            record["bytes"] = path.stat().st_size
            members = (zip_members(path, camera, group, counts) if extension == "zip"
                       else parquet_members(path, pq, counts))
            for identifier, component, member in members:
                if identifier not in known_chunks:
                    counts["unindexed_members"] += 1
                elif known_chunks[identifier] != chunk:
                    counts["wrong_chunk_members"] += 1
                else:
                    matches = matched.setdefault(component, {})
                    if identifier in matches and extension == "zip":
                        counts["duplicate_members"] += 1
                        matches[identifier] = None
                    else:
                        matches[identifier] = member
        except (BadZipFile, OSError, ValueError, TypeError, OverflowError, RuntimeError) as error:
            record["error"] = str(error)
        else:
            key = "camera" if group == "camera" else "egomotion"
            chunks_seen[key].add(chunk)
            for component, matches in matched.items():
                if extension == "zip":
                    matches = {identifier: member for identifier, member in matches.items()
                               if member is not None}
                counts[component] = len(matches)
                if component in components:
                    components[component].update(matches)
                else:
                    for identifier, member in matches.items():
                        motion.setdefault(identifier, (relative, member))
        record.update(counts)

    expected = {int(chunk) for chunk in known_chunks.values() if chunk is not None}
    inventory["chunks"] = {
        group: {"mounted_readable": len(chunks),
                "missing_catalogue_chunks": sorted(expected - chunks),
                "unindexed_chunks": sorted(chunks - expected)}
        for group, chunks in chunks_seen.items()
    }
    corrupt = sum("error" in record for record in inventory["archives"])
    if corrupt:
        issues.append(f"{corrupt} unreadable archive or label parquet files. See inventory.json.")
    return videos, timestamps, motion


def population_distributions(clips, fields, output):
    with (output / "distributions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("population", "field", "value", "count", "percent", "denominator"))
        for population in PERCENT_POPULATIONS:
            subset = clips if population == "catalogue" else clips.loc[clips[population]]
            denominator = len(subset)
            if not denominator:
                continue
            for field in fields:
                values = subset[field].astype("string").fillna("[missing]")
                counts = values.mask(values.str.strip().eq(""), "[missing]").value_counts()
                for value, count in counts.items():
                    writer.writerow((population, field, value, count,
                                     f"{100 * count / denominator:.6f}", denominator))


def categorical_fields(clips, pd):
    required = {
        "split", "manifest_split", "country", "month", "time_of_day", "clip_is_valid",
        "camera_mp4_local", "camera_timestamps_local", "egomotion_local", "local_available",
        "training_candidate", "availability_diagnostic",
    }
    excluded = {"chunk", "egomotion_path", "egomotion_member"}
    fields = []
    for field, series in clips.items():
        if field in required or field.startswith("sensor__") or pd.api.types.is_bool_dtype(series):
            fields.append(field)
        elif field not in excluded and (
            isinstance(series.dtype, pd.CategoricalDtype)
            or (pd.api.types.is_string_dtype(series.dtype) and series.nunique() <= 128)
        ):
            fields.append(field)
    return fields


def inspect(root, camera, output, pd, pq, summary, inventory):
    issues = summary["issues"]
    source = read_table(root, CLIP_INDEX, pd, inventory, issues)
    if source is None:
        return "diagnostic"
    clips = pd.DataFrame(index=source.index)
    chunk = pick_column(source.columns, "chunk")
    if chunk is None:
        issues.append("The clip index provides no chunk assignment column.")
    clips["chunk"] = source[chunk].map(chunk_id).astype("Int64") if chunk is not None else pd.NA
    valid = pick_column(source.columns, "clip_is_valid")
    if valid is None:
        issues.append("The clip index provides no validity column.")
    clips["clip_is_valid"] = (source[valid].map(boolean).astype("boolean")
                              if valid is not None else pd.NA)
    clips["split"] = pd.NA
    summary["split_source"] = split_values(root, source, clips, pd, inventory, issues)
    clips["split"] = clips["split"].astype("string").str.strip().str.lower().replace("", pd.NA)
    allowed = local_policy(root, clips, pd, summary, inventory)

    reserved = {
        "clip_id", "camera_mp4_local", "camera_timestamps_local", "egomotion_local",
        "egomotion_path", "egomotion_member", "local_available", "training_candidate",
        "availability_diagnostic",
    }
    collection = read_table(root, COLLECTION, pd, inventory, issues)
    if collection is None and not inventory["tables"][COLLECTION]["exists"]:
        issues.append(f"{COLLECTION} is missing.")
    for field in ("country", "month", "time_of_day"):
        collection_field = pick_column(collection.columns, field) if collection is not None else None
        index_field = pick_column(source.columns, field)
        clips[field] = pd.NA
        if collection_field is not None:
            clips[field] = collection[collection_field].reindex(clips.index)
            collection = collection.drop(columns=collection_field)
        elif index_field is not None:
            clips[field] = source[index_field]
    add_metadata(clips, collection, pd, reserved=reserved)

    # Retain additional categorical fields supplied by the clip index.
    used = {pick_column(source.columns, field) for field in ALIASES}
    add_metadata(clips, source.drop(columns=[column for column in source if column in used]), pd, "index__")
    for relative in PRESENCE:
        features = read_table(root, relative, pd, inventory, issues)
        if features is not None:
            add_metadata(clips, features, pd, "sensor__")
            summary["sensor_presence_source"] = relative
            break
    else:
        summary["sensor_presence_source"] = None
        issues.append("No usable sensor presence table was found.")

    known_chunks = {
        identifier: int(chunk) if pd.notna(chunk) else None
        for identifier, chunk in clips["chunk"].items() if pd.notna(identifier)
    }
    videos, timestamps, motion = scan_assets(root, camera, known_chunks, pq, inventory, issues)
    clips["camera_mp4_local"] = clips.index.isin(videos)
    clips["camera_timestamps_local"] = clips.index.isin(timestamps)
    clips["egomotion_local"] = clips.index.isin(motion)
    clips["egomotion_path"] = clips.index.map({identifier: path for identifier, (path, _) in motion.items()})
    clips["egomotion_member"] = clips.index.map({identifier: member for identifier, (_, member) in motion.items()})
    clips["local_available"] = (
        clips["camera_mp4_local"] & clips["camera_timestamps_local"] & clips["egomotion_local"]
    )
    clips["training_candidate"] = (
        clips["local_available"] & clips["clip_is_valid"].eq(True).fillna(False)
        & clips["split"].isin(("train", "training")) & allowed
    )
    diagnostics = pd.Series("", index=clips.index, dtype="string")
    for missing, label in (
        (clips.index.isna(), "missing_or_duplicate_clip_id"),
        (clips["chunk"].isna(), "missing_or_invalid_chunk"),
        (~clips["camera_mp4_local"], "missing_camera_mp4"),
        (~clips["camera_timestamps_local"], "missing_camera_timestamps"),
        (~clips["egomotion_local"], "missing_egomotion"),
    ):
        diagnostics.loc[missing] += "|" + label
    clips["availability_diagnostic"] = diagnostics.str.lstrip("|").replace("", "available")

    missing_validity = int(clips["clip_is_valid"].isna().sum())
    missing_split = int(clips["split"].isna().sum())
    summary["counts"] = {
        "catalogue": len(clips),
        "catalogue_unique_clip_ids": len(known_chunks),
        "catalogue_chunks": int(clips["chunk"].nunique()),
        "missing_or_duplicate_clip_id_rows": int(clips.index.isna().sum()),
        "missing_or_invalid_chunk_rows": int(clips["chunk"].isna().sum()),
        "missing_split": missing_split,
        "missing_validity": missing_validity,
        "invalid_clips": int(clips["clip_is_valid"].eq(False).sum()),
        **{name: int(clips[name].sum()) for name in (
            "camera_mp4_local", "camera_timestamps_local", "egomotion_local",
            "local_available", "training_candidate",
        )},
    }
    summary["categorical_fields"] = categorical_fields(clips, pd)
    population_distributions(clips, summary["categorical_fields"], output)
    # Order explicitly so source metadata with similar labels never replaces a scan result.
    columns = [name for name in clips if name not in reserved] + [
        "camera_mp4_local", "camera_timestamps_local", "egomotion_local", "egomotion_path",
        "egomotion_member", "local_available", "training_candidate", "availability_diagnostic",
    ]
    clips[columns].to_csv(output / "clips.csv.gz", compression="gzip")
    if summary["counts"]["local_available"] < len(clips):
        issues.append("Some catalogue rows lack one or more required local assets.")
    if missing_validity or missing_split:
        issues.append("Some catalogue rows lack split or validity information.")
    return "partial" if issues else "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Dataset directory or HF cache repository.")
    parser.add_argument("--search-root", type=Path, default=Path("/dataset"),
                        help="Directory for bounded auto-discovery (default: /dataset).")
    parser.add_argument("--output-dir", type=Path,
                        help="Artifact directory (default: $RUN_DIR/physical_ai_av).")
    parser.add_argument("--camera", default=DEFAULT_CAMERA,
                        help=f"Camera modality to check (default: {DEFAULT_CAMERA}).")
    parser.add_argument("--motion-sample", type=int, default=0, metavar="N",
                        help="Profile up to N training candidates using egomotion (default: skip).")
    parser.add_argument("--seed", type=int, default=42, help="Motion sampling seed (default: 42).")
    args = parser.parse_args()
    if not re.fullmatch(r"camera_[a-zA-Z0-9_]+", args.camera):
        parser.error("--camera requires a camera modality name")
    if args.motion_sample < 0:
        parser.error("--motion-sample must be nonnegative")
    output = args.output_dir or Path(os.environ.get("RUN_DIR") or ".") / "physical_ai_av"
    output.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        (output / name).unlink(missing_ok=True)

    inventory = {"tables": {}, "asset_directories": {}, "archives": []}
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": None, "camera": args.camera, "issues": [],
        "method": {
            "asset_matching": "Nonempty ZIP entries matched by clip ID and chunk. "
                              "Egomotion parquet reads project only clip IDs.",
            "zip_verification": "Central directory only. Media bytes and CRCs are not checked.",
            "local_available": "A camera MP4, camera timestamps, and egomotion locally indexed.",
            "training_candidate": "Local assets, valid, official train and, if present, active manifest train, excluding deleted IDs.",
            "percentage_denominator": "All rows in the given population, including missing values.",
        },
    }
    explicit = args.root or os.environ.get("PHYSICAL_AI_AV_ROOT")
    if not explicit and args.search_root == MOUNT.parent and (MOUNT / CLIP_INDEX).is_file():
        explicit = MOUNT
    start = Path(explicit or args.search_root).expanduser().absolute()
    print(f"Looking for {CLIP_INDEX} under {start}", flush=True)
    root = discover(start, inventory)
    status = "diagnostic"
    if root is None:
        num_candidates = len(inventory["discovery"]["candidates"])
        if num_candidates > 1:
            summary["issues"].append(
                "Multiple PhysicalAI-AV roots were found. Pass --root with an exact dataset "
                "or snapshot directory. Candidate paths are in inventory.json."
            )
        else:
            summary["issues"].append(
                f"No PhysicalAI-AV root containing {CLIP_INDEX} was found under {start}. "
                "Verify the mount or set --root / PHYSICAL_AI_AV_ROOT."
            )
    else:
        summary["root"] = str(root)
        inventory["supplemental_preview"] = {}
        for name in ("extra_test_clips", "multicam_clips", "trimmed_clips"):
            folder = root / name
            if folder.is_dir():
                try:
                    with os.scandir(folder) as entries:
                        inventory["supplemental_preview"][name] = [
                            entry.name for _, entry in zip(range(20), entries)
                        ]
                except OSError as error:
                    summary["issues"].append(str(error))
        if inventory["supplemental_preview"]:
            summary["issues"].append("Supplemental folders previewed only. Asset counts cover standard camera/ and labels/ paths.")
        if inventory["discovery"]["limited"]:
            summary["issues"].append("Dataset discovery reached its directory or entry limit.")
        try:
            import pandas as pd
            import pyarrow.parquet as pq
        except ImportError as error:
            summary["issues"].append(
                f"Parquet inspection requires pandas and pyarrow in this Python environment: {error}"
            )
            for relative in (CLIP_INDEX, MANIFEST, DELETED, *SPLITS, COLLECTION, *PRESENCE):
                inventory["tables"][relative] = {"exists": (root / relative).is_file()}
        else:
            print(f"Inspecting {root}", flush=True)
            status = inspect(root, args.camera, output, pd, pq, summary, inventory)

    summary["status"] = status
    write_json(output / "inventory.json", inventory)
    write_json(output / "summary.json", summary)
    print(f"PhysicalAI-AV inspection [{status}]. Artifacts: {output}")
    if "counts" in summary:
        counts = summary["counts"]
        print(f"Catalogue: {counts['catalogue']:,} rows in {counts['catalogue_chunks']:,} chunks. "
              f"Local: {counts['local_available']:,}. Training candidates: {counts['training_candidate']:,}.")
    for issue in summary["issues"]:
        print(f"  {issue}")
    if args.motion_sample and status != "diagnostic":
        if __package__:
            from .profile_av_motion import profile_motion
        else:
            from profile_av_motion import profile_motion
        profile_motion(output, sample_size=args.motion_sample, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
