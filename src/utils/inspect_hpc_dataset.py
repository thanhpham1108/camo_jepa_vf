#!/usr/bin/env python3
"""Inspect the new VF data on HPC and save a folder inventory under RUN_DIR."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOTS = (
    Path("/dataset/camo_jepa/data1208"),
    Path("/dataset/camo_jepa/fix_data_26Nov28"),
)


def inspect_root(root: Path) -> dict:
    folders = {}
    error_samples = []
    error_count = 0

    def record_error(error: OSError) -> None:
        nonlocal error_count
        error_count += 1
        if len(error_samples) < 50:
            error_samples.append(str(error))

    for path, dirs, files in os.walk(root, onerror=record_error, followlinks=False):
        folder = Path(path)
        relative = folder.relative_to(root).as_posix()
        formats = {}
        symlinks = 0
        newest_mtime = None
        for name in sorted(dirs + files):
            entry = folder / name
            try:
                info = entry.lstat()
            except OSError as error:
                record_error(error)
                continue
            if stat.S_ISLNK(info.st_mode):
                symlinks += 1
            if not stat.S_ISREG(info.st_mode):
                continue
            suffix = entry.suffix.lower() or "[no extension]"
            group = formats.setdefault(suffix, {"files": 0, "bytes": 0, "first": name})
            group["files"] += 1
            group["bytes"] += info.st_size
            group["last"] = name
            if newest_mtime is None or info.st_mtime > newest_mtime:
                newest_mtime = info.st_mtime
        folders[relative] = {
            "files_direct": sum(group["files"] for group in formats.values()),
            "bytes_direct": sum(group["bytes"] for group in formats.values()),
            "symlinks_direct": symlinks,
            "latest_file_mtime_utc": (
                datetime.fromtimestamp(newest_mtime, timezone.utc).isoformat()
                if newest_mtime is not None else None
            ),
            "formats": formats,
        }

    return {
        "root": str(root),
        "folders": dict(sorted(folders.items())),
        "error_count": error_count,
        "error_samples": error_samples,
    }


def summarize(report: dict) -> list[str]:
    status = "unavailable" if not report["folders"] else "partial" if report["error_count"] else "ok"
    lines = [f"\n{report['root']} [{status}]"]
    groups: dict[str, Counter] = {}
    formats: Counter = Counter()
    totals: Counter = Counter()
    for path, folder in report["folders"].items():
        counts = Counter(directories=1, files=folder["files_direct"],
                         bytes=folder["bytes_direct"], symlinks=folder["symlinks_direct"])
        totals.update(counts)
        groups.setdefault(path.split("/", 1)[0], Counter()).update(counts)
        formats.update({suffix: values["files"] for suffix, values in folder["formats"].items()})

    lines.append(f"  {len(groups) - int('.' in groups)} top-level folders, "
                 f"{totals['directories']} scanned directories, {totals['files']:,} files, "
                 f"{totals['bytes'] / 1024**3:.3f} GiB, {totals['symlinks']:,} symlinks")
    lines.append("  File types: " + (", ".join(f"{ext}={count:,}" for ext, count in formats.most_common()) or "none"))
    for group, counts in groups.items():
        label = "(root files)" if group == "." else group + "/"
        if group != "." or counts["files"] or counts["symlinks"]:
            lines.append(f"    {label}: {counts['files']:,} files, "
                         f"{counts['bytes'] / 1024**3:.3f} GiB, {counts['symlinks']:,} symlinks")
    if report["error_count"]:
        lines.append(f"  Scan errors: {report['error_count']:,} (see inventory.json)")
        lines.extend(f"    {error}" for error in report["error_samples"][:3])
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", help="Root to inspect (repeatable).")
    args = parser.parse_args()
    output = Path(os.environ.get("RUN_DIR", "/workspaces/result/run_dir")) / "dataset_check"
    output.mkdir(parents=True, exist_ok=True)

    generated = datetime.now(timezone.utc).isoformat()
    lines = [f"Dataset inspection at {generated}",
             "Regular file sizes are apparent sizes. Nested symlinks are counted without following them.",
             "Filename samples are lexicographic. File modification time is not upload time."]
    reports = []
    for root in args.root or DEFAULT_ROOTS:
        print(f"Inspecting {root}", flush=True)
        report = inspect_root(root)
        reports.append(report)
        section = summarize(report)
        lines.extend(section)
        print("\n".join(section), flush=True)

    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output / "inventory.json").open("w", encoding="utf-8") as stream:
        json.dump({"generated_utc": generated, "roots": reports}, stream, indent=2)
        stream.write("\n")
    print(f"Saved summary.txt and inventory.json under {output}")
    if not any(report["folders"] for report in reports):
        print("No requested dataset root could be scanned.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
