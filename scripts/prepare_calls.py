"""Flatten raw call directories into the one-call-per-row jsonl DataFlow reads.

The legacy operators paired files inside a directory by filename prefix:

    {prefix}_metadata.json                  -> order info and QA scores
    {prefix}_transcription_script_0.json    -> per-turn transcript

DataFlow storage yields a pandas DataFrame, so pairing happens here, once, up front
rather than inside every operator.

Usage:
    python scripts/prepare_calls.py <source_dir> <output.jsonl>
"""

import argparse
import json
import os
import sys

METADATA_SUFFIX = "_metadata.json"
TRANSCRIPTION_SUFFIX = "_transcription_script_0.json"


def collect_calls(source_dir: str) -> list:
    """Pair metadata and transcription files by their shared filename prefix."""
    if not os.path.isdir(source_dir):
        raise NotADirectoryError(f"Source directory does not exist: {source_dir}")

    pairs = {}
    for file_name in sorted(os.listdir(source_dir)):
        if file_name.endswith(METADATA_SUFFIX):
            prefix = file_name[: -len(METADATA_SUFFIX)]
            pairs.setdefault(prefix, {})["metadata"] = os.path.join(source_dir, file_name)
        elif file_name.endswith(TRANSCRIPTION_SUFFIX):
            prefix = file_name[: -len(TRANSCRIPTION_SUFFIX)]
            pairs.setdefault(prefix, {})["transcript"] = os.path.join(source_dir, file_name)

    rows = []
    for prefix, paths in pairs.items():
        if "metadata" not in paths:
            print(f"[warn] 转录文件 {prefix} 未找到对应的元数据文件，已跳过", file=sys.stderr)
            continue
        row = {"call_id": prefix, "metadata": _load_json(paths["metadata"], {})}
        row["transcript"] = _load_json(paths.get("transcript"), [])
        rows.append(row)
    return rows


def _load_json(path, default):
    if not path or not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[warn] 读取 {path} 失败：{e}", file=sys.stderr)
        return default


def write_jsonl(rows: list, output_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", help="Directory holding the raw metadata/transcription pairs")
    parser.add_argument("output", help="Destination .jsonl path")
    args = parser.parse_args()

    rows = collect_calls(args.source_dir)
    write_jsonl(rows, args.output)
    print(f"Wrote {len(rows)} calls to {args.output}")


if __name__ == "__main__":
    main()
