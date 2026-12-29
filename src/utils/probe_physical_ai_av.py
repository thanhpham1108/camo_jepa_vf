#!/usr/bin/env python3
"""Sample the layout and schemas of a PhysicalAI AV mount before running a census.

Run once with python3 -u src/utils/probe_physical_ai_av.py. No network access,
video decoding, archive extraction, or dependency on the full inventory scripts.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import zipfile
import zlib
from collections import Counter, deque
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path, PurePosixPath

try:
    import pyarrow.parquet as pq
except (ImportError, OSError) as error:
    pq = None
    ARROW_ERROR = str(error)


# Bound directory enumeration and metadata reads independently of the dataset size.
ENTRIES_PER_DIR = 4096
DIRS_PER_BRANCH = 48
MAX_BRANCHES = 40
MAX_REPORTS = 240
MAX_MEMBER = 8 * 1024**2
MAX_INNER_BYTES = 96 * 1024**2
MAX_GROUP_BYTES = 32 * 1024**2
SAMPLE_ROWS = 4
ERRORS = (OSError, ValueError, TypeError, RuntimeError, EOFError, OverflowError,
          zipfile.BadZipFile, zlib.error, csv.Error)
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
# Only show short, structured values useful for joining and interpreting tables.
SAMPLE_COLUMN = re.compile(
    r"clip(_id|_uuid|_is_valid)?|uuid|chunk(_id)?|.*split.*|subset|is_\w+|"
    r"country(_code)?|month|time_of_day|timestamp(_us)?|camera(_name)?|sensor(_name)?|"
    r"scenario(_type)?|source|status|feature|class(_name)?|vx|vy|curvature", re.I
)


def family(name):
    """Group repeated clip/chunk names while retaining the sensor and file type."""
    return re.sub(r"(?<=chunk_)\d+|\d{6,}", "#", UUID.sub("{clip}", name))


def inspect_parquet(source):
    with pq.ParquetFile(source) as table:
        schema = table.schema_arrow
        result = {
            "rows": table.metadata.num_rows, "row_groups": table.num_row_groups,
            "columns": [{"name": f.name, "type": str(f.type)[:300]} for f in schema],
            "index": (schema.pandas_metadata or {}).get("index_columns", []),
        }
        columns = [f.name for f in schema if SAMPLE_COLUMN.fullmatch(f.name)
                   and f.type.num_fields == 0][:20]
        if not table.num_row_groups or not columns:
            return result
        group = table.metadata.row_group(0)
        size = sum(group.column(i).total_uncompressed_size for i in range(group.num_columns)
                   if group.column(i).path_in_schema in columns)
        if size > MAX_GROUP_BYTES:
            result["preview_skipped"] = "selected columns exceed row group budget"
            return result
        batch = next(table.iter_batches(batch_size=SAMPLE_ROWS, row_groups=[0],
                                        columns=columns, use_threads=False), None)
        if batch is not None:
            result["first_rows"] = [
                {key: None if value is None else str(value)[:100] for key, value in row.items()}
                for row in batch.to_pylist()
            ]
        return result


def inspect_zip(path, relative, report):
    examples = {}
    types = Counter()
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = PurePosixPath(entry.filename)
            types[name.suffix.lower() or "[none]"] += 1
            key = family(name.name)
            if key in examples or len(examples) >= 16:
                continue
            sample = examples[key] = {"name": entry.filename, "bytes": entry.file_size}
            if name.suffix.lower() != ".parquet" or pq is None:
                continue
            if entry.file_size > MAX_MEMBER or report["inner_bytes"] + entry.file_size > MAX_INNER_BYTES:
                sample["preview_skipped"] = "member byte limit"
                continue
            try:
                report["inner_bytes"] += entry.file_size
                sample["parquet"] = inspect_parquet(io.BytesIO(archive.read(entry)))
            except ERRORS as error:
                report["issues"].append(f"{relative}!{entry.filename}: {error}")
    return {"member_extensions": dict(types), "members": list(examples.values())}


def describe(path, root, report):
    relative = path.relative_to(root).as_posix()
    info = report["samples"][relative] = {}
    try:
        info["bytes"] = path.stat().st_size
        if path.name.startswith("split_manifest.before_"):
            info["role"] = "backup, listed only"
        elif path.suffix.lower() == ".zip":
            info["zip"] = inspect_zip(path, relative, report)
        elif path.suffix.lower() == ".parquet" and pq is not None:
            info["parquet"] = inspect_parquet(path)
        elif path.name == "features.csv":
            with path.open("rb") as stream:
                rows = csv.reader(io.StringIO(stream.read(65536).decode("utf-8-sig", "replace")))
                info["csv_preview"] = [[cell[:240] for cell in row[:12]] for row in islice(rows, 6)]
        elif path.name in ("multicam_progress.txt", "extra_test_progress.txt"):
            with path.open("rb") as stream:
                info["progress"] = stream.read(512).decode("utf-8", "replace")
    except ERRORS as error:
        report["issues"].append(f"{relative}: {error}")


def scan_directory(folder, root, report, depth, max_depth):
    relative = folder.relative_to(root).as_posix()
    record = report["directories"][relative] = {}
    dirs, files, links = [], [], []
    try:
        with os.scandir(folder) as entries:
            for i, entry in enumerate(entries):
                if i == ENTRIES_PER_DIR:
                    record["entry_limit"] = True
                    break
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(entry.name)
                elif entry.is_symlink():
                    links.append(entry.name)
                    # Hugging Face snapshots often use symlinks to regular files.
                    if entry.is_file():
                        files.append(entry.name)
                elif entry.is_file(follow_symlinks=False):
                    files.append(entry.name)
    except OSError as error:
        report["issues"].append(f"{relative}: {error}")
    dirs.sort()
    files.sort()
    record.update(dirs_seen=len(dirs), files_seen=len(files), symlinks_seen=len(links),
                  link_examples=links[:4], directory_examples=dirs[:32],
                  file_extensions=dict(Counter(Path(f).suffix.lower() or "[none]" for f in files)))
    # At the root inspect the control tables individually. In sensor and clip
    # folders, sample one file per name pattern rather than every chunk.
    samples = {}
    for name in files:
        key = name if depth == 0 else family(name)
        samples.setdefault(key, name)
    limit = 64 if depth == 0 else 12
    priority = {".parquet": 0, ".zip": 1, ".mp4": 2}
    selected = sorted(samples.values(), key=lambda f: (
        f.startswith("split_manifest.before_"), priority.get(Path(f).suffix.lower(), 3), f
    ))[:limit]
    record["file_examples"] = selected
    for name in selected:
        if len(report["samples"]) >= MAX_REPORTS:
            report["sample_limit"] = True
            break
        describe(folder / name, root, report)
    if depth + 1 >= max_depth:
        record["children_skipped"] = len(dirs)
        return []
    # Cover camera views and label modalities. Sample only a few sibling clip IDs.
    width = MAX_BRANCHES if depth == 0 else (24 if depth == 1 and len(dirs) <= 24 else 3)
    record["children_skipped"] = max(0, len(dirs) - width)
    return [folder / name for name in dirs[:width]]


def probe(root, max_depth):
    report = {
        "root": str(root), "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Structural samples only. Counts are direct entries seen. No video validation.",
        "limits": {"max_depth": max_depth, "entries_per_dir": ENTRIES_PER_DIR,
                   "dirs_per_branch": DIRS_PER_BRANCH, "file_reports": MAX_REPORTS,
                   "zip_member_bytes": MAX_MEMBER, "zip_total_bytes": MAX_INNER_BYTES},
        "directories": {}, "samples": {}, "issues": [], "inner_bytes": 0,
    }
    if pq is None:
        report["issues"].append(f"Parquet previews unavailable: {ARROW_ERROR}")
    branches = scan_directory(root, root, report, 0, max_depth)
    # Round-robin keeps a large camera tree from exhausting the other branches' budget.
    queues = [deque([(branch, 1)]) for branch in branches]
    for _ in range(DIRS_PER_BRANCH):
        if not any(queues):
            break
        for queue in queues:
            if queue:
                folder, depth = queue.popleft()
                children = scan_directory(folder, root, report, depth, max_depth)
                queue.extend((child, depth + 1) for child in children)
    report["unvisited_queued_dirs"] = sum(map(len, queues))
    return report


def tree_text(report):
    lines = [report["root"], report["scope"], "Examples only. A + indicates truncated enumeration."]
    for path, details in sorted(report["directories"].items()):
        plus = "+" if details.get("entry_limit") else ""
        lines.append(f"\n{path}/  ({details['dirs_seen']}{plus} dirs, {details['files_seen']}{plus} files)")
        if details["children_skipped"]:
            lines.append(f"  {details['children_skipped']} children omitted by depth/width limits")
        for child in details["directory_examples"]:
            if (Path(path) / child).as_posix() not in report["directories"]:
                lines.append(f"  {child}/ ...")
        for name in details["file_examples"]:
            info = report["samples"].get((Path(path) / name).as_posix(), {})
            suffix = f"  ({info['bytes']:,} bytes)" if "bytes" in info else ""
            lines.append(f"  {name}{suffix}")
            if "parquet" in info:
                table = info["parquet"]
                columns = ", ".join(c["name"] for c in table["columns"][:16])
                lines.append(f"    {table['rows']:,} rows | {columns}")
            if "zip" in info:
                for member in info["zip"]["members"]:
                    lines.append(f"    > {member['name']}")
    if report.get("sample_limit") or report["unvisited_queued_dirs"]:
        lines.append("Sampling budget reached. See probe.json for limits.")
    lines.extend(f"Warning: {issue}" for issue in report["issues"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("PHYSICAL_AI_AV_ROOT") or "/dataset/PhysicalAI")
    parser.add_argument("--max-depth", type=int, default=8, help="Root is depth 0, immediate entries are depth 1")
    args = parser.parse_args()
    if args.max_depth < 1:
        parser.error("--max-depth must be positive")
    root = args.root.expanduser().absolute()
    output = Path(os.environ.get("RUN_DIR") or ".") / "physical_ai_probe"
    if output.resolve().is_relative_to(root.resolve()):
        parser.error("RUN_DIR must be outside the dataset")
    print(f"Probing {root}", flush=True)
    report = probe(root, args.max_depth)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tree.txt").write_text(tree_text(report), encoding="utf-8", errors="replace")
    (output / "probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Sampled {len(report['directories'])} folders and {len(report['samples'])} files. "
          f"{len(report['issues'])} warnings. Reports: {output}")
    for issue in report["issues"][:5]:
        print(f"Warning: {issue}")


if __name__ == "__main__":
    main()
