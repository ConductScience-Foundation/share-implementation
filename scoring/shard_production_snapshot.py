"""Split byte-sorted raw ``psql`` JSONL into bounded hash shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Optional, Sequence

from .normalized_production_snapshot import (
    SOURCE_SCHEMA_NAME,
    SOURCE_SCHEMA_SHA256,
    SOURCE_SCHEMA_VERSION,
    SOURCE_STREAM_FORMAT,
    SOURCE_STREAM_TRANSPORT,
    NormalizedRecordError,
    repository_policy,
)


SHARD_MANIFEST_NAME = "normalized-production-shards"
SHARD_MANIFEST_VERSION = "1.0.1"
SHARD_ALGORITHM = "sha256-record-id-mod-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ShardExportError(RuntimeError):
    """The raw psql stream cannot be published as deterministic source shards."""


def _utf8_id_bytes(record_id: str) -> bytes:
    try:
        return record_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("record_id must be valid Unicode encodable as UTF-8") from exc


def shard_index_for_id(record_id: str, shard_count: int) -> int:
    """Map one exact UTF-8 record ID to a stable zero-based shard index."""

    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(_utf8_id_bytes(record_id)).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % shard_count


def shard_filename(shard_index: int, shard_count: int) -> str:
    width = max(5, len(str(shard_count - 1)))
    return f"shard-{shard_index:0{width}d}-of-{shard_count:0{width}d}.jsonl"


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    payload = (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _flush_buffer(path: Path, buffer: bytearray) -> None:
    if not buffer:
        return
    with path.open("ab") as stream:
        stream.write(buffer)
        stream.flush()
    buffer.clear()


def _sync_file(path: Path) -> None:
    """Make all buffered shard bytes durable before atomic publication."""

    with path.open("ab") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value} is not allowed")


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON object key {key!r} is not allowed")
        value[key] = item
    return value


def shard_jsonl_stream(
    stream: BinaryIO,
    *,
    output_dir: Path,
    manifest_path: Path,
    repository_id: str,
    shard_count: int,
    expected_count: int,
    source_snapshot_ref: str,
    source_manifest_uri: str,
    source_manifest_sha256: str,
    buffer_bytes: int = 64 * 1024,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Route one C-collated raw psql stream to deterministic JSONL shards."""

    if shard_count < 1:
        raise ShardExportError("shard_count must be positive")
    if expected_count < 0:
        raise ShardExportError("expected_count must be non-negative")
    if buffer_bytes < 1024:
        raise ShardExportError("buffer_bytes must be at least 1024")
    if not source_snapshot_ref.strip():
        raise ShardExportError("source_snapshot_ref is required")
    if not source_manifest_uri.strip():
        raise ShardExportError("source_manifest_uri is required")
    if _SHA256.fullmatch(source_manifest_sha256) is None:
        raise ShardExportError(
            "source_manifest_sha256 must be a lowercase SHA-256 digest"
        )
    policy = repository_policy(repository_id)
    repository_id = policy["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    final_paths = [
        output_dir / shard_filename(index, shard_count) for index in range(shard_count)
    ]
    partial_paths = [path.with_name(path.name + ".partial") for path in final_paths]
    owned_paths = [*final_paths, *partial_paths, manifest_path]
    if len({path.resolve() for path in owned_paths}) != len(owned_paths):
        raise ShardExportError("manifest and shard paths must be distinct")
    existing = [path for path in owned_paths if path.exists()]
    if existing and not overwrite:
        raise ShardExportError(
            "owned shard output already exists; use --overwrite to replace it"
        )
    for path in existing:
        path.unlink()
    for path in partial_paths:
        path.touch()

    counts = [0] * shard_count
    byte_counts = [0] * shard_count
    digests = [hashlib.sha256() for _ in range(shard_count)]
    buffers = [bytearray() for _ in range(shard_count)]
    input_digest = hashlib.sha256()
    input_bytes = 0
    input_rows = 0
    previous_id_bytes: Optional[bytes] = None

    for physical_line, raw_line in enumerate(stream, start=1):
        input_digest.update(raw_line)
        input_bytes += len(raw_line)
        if not raw_line.strip():
            continue
        try:
            record = json.loads(
                raw_line.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ShardExportError(
                f"psql JSONL line {physical_line} is malformed: {exc}"
            ) from exc
        if not isinstance(record, Mapping):
            raise ShardExportError(f"psql JSONL line {physical_line} must be an object")
        record_id = record.get("id")
        source_repository = record.get("repository")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ShardExportError(
                f"psql JSONL line {physical_line} lacks a non-empty records.id"
            )
        try:
            record_id_bytes = _utf8_id_bytes(record_id)
        except ValueError as exc:
            raise ShardExportError(
                f"psql JSONL line {physical_line} has an invalid records.id: {exc}"
            ) from exc
        if not isinstance(source_repository, str):
            raise ShardExportError(
                f"psql JSONL line {physical_line} lacks records.repository"
            )
        try:
            source_repository_id = repository_policy(source_repository)["id"]
        except NormalizedRecordError as exc:
            raise ShardExportError(
                f"psql JSONL line {physical_line} has an unknown repository"
            ) from exc
        if source_repository_id != repository_id:
            raise ShardExportError(
                f"psql JSONL line {physical_line} repository does not match the run"
            )
        if previous_id_bytes is not None and record_id_bytes <= previous_id_bytes:
            raise ShardExportError(
                "psql JSONL must be strictly sorted and unique by UTF-8 records.id "
                'bytes (PostgreSQL ORDER BY r.id COLLATE "C")'
            )
        previous_id_bytes = record_id_bytes

        if raw_line.endswith(b"\r\n"):
            normalized_line = raw_line[:-2] + b"\n"
        elif raw_line.endswith(b"\n"):
            normalized_line = raw_line
        else:
            normalized_line = raw_line + b"\n"
        index = shard_index_for_id(record_id, shard_count)
        buffers[index].extend(normalized_line)
        counts[index] += 1
        byte_counts[index] += len(normalized_line)
        digests[index].update(normalized_line)
        input_rows += 1
        if len(buffers[index]) >= buffer_bytes:
            _flush_buffer(partial_paths[index], buffers[index])

    if input_rows != expected_count:
        for path in partial_paths:
            path.unlink(missing_ok=True)
        raise ShardExportError(
            f"source row count mismatch: expected {expected_count}, got {input_rows}; "
            "the upstream psql stream may be truncated"
        )

    for index in range(shard_count):
        _flush_buffer(partial_paths[index], buffers[index])
        if partial_paths[index].stat().st_size != byte_counts[index]:
            raise ShardExportError(f"shard {index} byte count did not reconcile")
        _sync_file(partial_paths[index])

    for partial, final in zip(partial_paths, final_paths):
        os.replace(partial, final)

    shards = [
        {
            "shard_index": index,
            "shard_count": shard_count,
            "shard_key": f"{SHARD_ALGORITHM}:{shard_count}:{index}",
            "uri": final_paths[index].name,
            "row_count": counts[index],
            "byte_count": byte_counts[index],
            "sha256": digests[index].hexdigest(),
        }
        for index in range(shard_count)
    ]
    manifest = {
        "manifest_contract": {
            "name": SHARD_MANIFEST_NAME,
            "version": SHARD_MANIFEST_VERSION,
        },
        "complete": True,
        "source_snapshot_ref": source_snapshot_ref,
        "source_snapshot_manifest": {
            "uri": source_manifest_uri,
            "sha256": source_manifest_sha256,
        },
        "repository_id": repository_id,
        "source_schema": {
            "name": SOURCE_SCHEMA_NAME,
            "version": SOURCE_SCHEMA_VERSION,
            "sha256": SOURCE_SCHEMA_SHA256,
        },
        "partition": {
            "algorithm": SHARD_ALGORITHM,
            "preimage": "UTF-8 bytes of exact records.id",
            "digest_interpretation": "unsigned big-endian integer modulo shard_count",
            "shard_count": shard_count,
            "input_sort": ['records.id COLLATE "C" ascending'],
            "input_sort_semantics": "strict lexicographic UTF-8 byte order",
            "output_sort": ["records.id ascending by exact UTF-8 bytes"],
        },
        "input": {
            "format": SOURCE_STREAM_FORMAT,
            "transport": dict(SOURCE_STREAM_TRANSPORT),
            "row_count": input_rows,
            "byte_count": input_bytes,
            "sha256": input_digest.hexdigest(),
        },
        "shards": shards,
        "reconciliation": {
            "expected_rows": expected_count,
            "input_rows": input_rows,
            "shard_rows": sum(counts),
            "valid": expected_count == input_rows == sum(counts),
        },
    }
    if not manifest["reconciliation"]["valid"]:
        raise ShardExportError("shard row counts did not reconcile")
    _atomic_json(manifest_path, manifest)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read raw PostgreSQL psql unaligned/tuples-only row_to_json::text "
            "JSONL, sorted by records.id COLLATE C, from stdin and emit "
            "deterministic SHA-256-modulo shards."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--source-snapshot-ref", required=True)
    parser.add_argument("--source-manifest-uri", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--buffer-bytes", type=int, default=64 * 1024)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = shard_jsonl_stream(
            sys.stdin.buffer,
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            repository_id=args.repository,
            shard_count=args.shard_count,
            expected_count=args.expected_count,
            source_snapshot_ref=args.source_snapshot_ref,
            source_manifest_uri=args.source_manifest_uri,
            source_manifest_sha256=args.source_manifest_sha256,
            buffer_bytes=args.buffer_bytes,
            overwrite=args.overwrite,
        )
    except (OSError, ShardExportError, NormalizedRecordError) as exc:
        raise SystemExit(f"shard export failed: {exc}") from exc
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "input_rows": manifest["input"]["row_count"],
                "shard_count": args.shard_count,
            },
            sort_keys=True,
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = (
    "SHARD_ALGORITHM",
    "SOURCE_STREAM_FORMAT",
    "ShardExportError",
    "shard_filename",
    "shard_index_for_id",
    "shard_jsonl_stream",
)
