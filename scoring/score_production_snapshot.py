"""Streaming production runner for normalized SHARE 2.0 score snapshots.

The primary artifact is exactly one complete, sorted ``record-scores-csv-v1``
shard. Canonical evidence JSON Lines is optional and bounded; full-corpus runs
reconstruct state from masks plus the pinned adapter and repository policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, Optional, Sequence

from .normalized_production_snapshot import (
    POLICY_NAME,
    POLICY_SHA256,
    POLICY_VERSION,
    RECORD_SCORES_FORMAT,
    REPOSITORY_IDS,
    SOURCE_SCHEMA_NAME,
    SOURCE_SCHEMA_SHA256,
    SOURCE_SCHEMA_VERSION,
    STATUS_CODES,
    NormalizedProductionContractError,
    NormalizedRecordError,
    adapter_identity,
    canonical_json_line,
    compact_score_row,
    not_evaluable_signals,
    repository_policy,
    adapt_normalized_record,
    score_normalized_record_compact,
    supported_signals,
)
from .result_contract import RESULT_CONTRACT_FILE_SHA256
from .shard_production_snapshot import SHARD_ALGORITHM, shard_index_for_id
from .share2_candidate import (
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_RUBRIC_VERSION,
    IMPLEMENTATION_VERSION,
    candidate_signal_ids,
)


CSV_FIELDS = (
    "score_run_id",
    "record_id",
    "shard_index",
    "source_record_key",
    "status",
    "total_score",
    "stewardship_score",
    "harmonization_score",
    "access_score",
    "reusability_score",
    "engagement_score",
    "supported_mask",
    "evaluable_mask",
    "passed_mask",
    "source_missing_mask",
    "failed_mask",
    "evidence_ref",
    "evidence_sha256",
    "score_digest",
    "error_code",
    "error_ref",
)
MANIFEST_NAME = "record-scores-manifest"
MANIFEST_VERSION = "1.0.0"
CHECKPOINT_NAME = "record-scores-checkpoint"
CHECKPOINT_VERSION = "1.0.0"
MAX_EVIDENCE_ROWS = 10_000
RANGE_SHARD_ALGORITHM = "predeclared-id-range-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\."
    r"(0|[1-9]\d*)\."
    r"(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_RECORDS_PREFIX = re.compile(r'^\s*\{\s*"records"\s*:\s*\[')


class BatchRunError(RuntimeError):
    """A shard cannot be published as a complete deterministic artifact."""


@dataclass(frozen=True)
class SourceUnit:
    ordinal: int
    value: Any
    raw_sha256: str
    parse_error: Optional[str] = None


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value} is not allowed")


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON object key {key!r} is not allowed")
        value[key] = item
    return value


def _iter_jsonl(path: Path) -> Iterator[SourceUnit]:
    ordinal = 0
    with path.open("rb") as stream:
        for physical_line, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            digest = hashlib.sha256(raw).hexdigest()
            try:
                value = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                yield SourceUnit(ordinal, value, digest)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                yield SourceUnit(
                    ordinal,
                    None,
                    digest,
                    f"JSONL line {physical_line}: {exc}",
                )
            ordinal += 1


def _iter_records_json(
    path: Path, chunk_chars: int = 1024 * 1024
) -> Iterator[SourceUnit]:
    decoder = json.JSONDecoder(
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    with path.open("r", encoding="utf-8", newline="") as stream:
        buffer = ""
        while not _RECORDS_PREFIX.match(buffer):
            chunk = stream.read(chunk_chars)
            if not chunk:
                raise BatchRunError(
                    "records-json input must be exactly an object with a records array"
                )
            buffer += chunk
            if len(buffer) > chunk_chars * 2 and not _RECORDS_PREFIX.match(buffer):
                raise BatchRunError("records-json envelope prefix is malformed")
        prefix = _RECORDS_PREFIX.match(buffer)
        if prefix is None:
            raise BatchRunError("records-json envelope prefix is malformed")
        buffer = buffer[prefix.end() :]

        ordinal = 0
        need_value = True
        while True:
            buffer = buffer.lstrip()
            while not buffer:
                chunk = stream.read(chunk_chars)
                if not chunk:
                    raise BatchRunError(
                        "records-json ended before records array closed"
                    )
                buffer += chunk
                buffer = buffer.lstrip()

            if buffer.startswith("]"):
                if not need_value and ordinal == 0:
                    raise BatchRunError("records-json parser reached an invalid state")
                suffix = buffer[1:] + stream.read()
                if not re.fullmatch(r"\s*}\s*", suffix):
                    raise BatchRunError(
                        "records-json must contain only the records array"
                    )
                return

            if not need_value:
                if not buffer.startswith(","):
                    raise BatchRunError(
                        f"records-json is missing a comma before record {ordinal}"
                    )
                buffer = buffer[1:].lstrip()
                need_value = True
                if buffer.startswith("]"):
                    raise BatchRunError("records-json may not contain a trailing comma")

            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                    raw_value = buffer[:end]
                    buffer = buffer[end:]
                    break
                except json.JSONDecodeError as exc:
                    chunk = stream.read(chunk_chars)
                    if not chunk:
                        raise BatchRunError(
                            f"records-json record {ordinal} is malformed: {exc}"
                        ) from exc
                    buffer += chunk
            yield SourceUnit(
                ordinal,
                value,
                hashlib.sha256(raw_value.encode("utf-8")).hexdigest(),
            )
            ordinal += 1
            need_value = False


def _detect_input_format(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return "jsonl"
    with path.open("rb") as stream:
        prefix = stream.read(4096).lstrip()
    return "records-json" if prefix.startswith(b"{") else "jsonl"


def iter_source_units(path: Path, input_format: str) -> Iterator[SourceUnit]:
    if input_format == "jsonl":
        return _iter_jsonl(path)
    if input_format == "records-json":
        return _iter_records_json(path)
    raise BatchRunError(f"unsupported input format {input_format}")


def scorer_identity() -> dict[str, str]:
    adapter_sha256 = adapter_identity()["sha256"]
    semantic = {
        "kind": "share2-candidate-scorer-v1",
        "producer_name": "share-implementation",
        "producer_version": IMPLEMENTATION_VERSION,
        "rubric_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "result_contract_sha256": RESULT_CONTRACT_FILE_SHA256,
        "adapter_sha256": adapter_sha256,
    }
    return {
        "name": "share-implementation",
        "version": IMPLEMENTATION_VERSION,
        "sha256": hashlib.sha256(_canonical_bytes(semantic)).hexdigest(),
    }


def build_score_digest(
    *,
    score_run_id: str,
    shard_index: int,
    record_id: str,
    source_record_key: str,
    status: str,
    total_score: Optional[int],
    bucket_scores: Optional[Mapping[str, int]],
    supported_mask: int,
    evaluable_mask: int,
    passed_mask: int,
    source_missing_mask: int,
    failed_mask: int,
    evidence_sha256: Optional[str],
    error_code: Optional[str],
) -> str:
    """Match the backend ``buildScoreDigest`` canonical preimage exactly."""

    preimage = {
        "kind": "share2-record-score-v1",
        "scoreRunId": score_run_id,
        "shardIndex": shard_index,
        "recordId": record_id,
        "sourceRecordKey": source_record_key,
        "status": status,
        "totalScore": total_score,
        "bucketScores": dict(bucket_scores) if bucket_scores is not None else None,
        "supportedMask": supported_mask,
        "evaluableMask": evaluable_mask,
        "passedMask": passed_mask,
        "sourceMissingMask": source_missing_mask,
        "failedMask": failed_mask,
        "evidenceSha256": evidence_sha256,
        "errorCode": error_code,
    }
    return hashlib.sha256(_canonical_bytes(preimage)).hexdigest()


def _status_name(status_code: int) -> str:
    inverse = {value: key for key, value in STATUS_CODES.items()}
    try:
        return inverse[status_code]
    except KeyError as exc:
        raise BatchRunError(f"unknown terminal status code {status_code}") from exc


def _successful_csv_row(
    *,
    score_run_id: str,
    shard_index: int,
    compact: Mapping[str, Any],
    evidence_ref: Optional[str],
    evidence_sha256: Optional[str],
) -> dict[str, Any]:
    status_name = _status_name(compact["status"])
    bucket_scores = {
        "S": int(compact["stewardship_score"]),
        "H": int(compact["harmonization_score"]),
        "A": int(compact["access_score"]),
        "R": int(compact["reusability_score"]),
        "E": int(compact["engagement_score"]),
    }
    digest = build_score_digest(
        score_run_id=score_run_id,
        shard_index=shard_index,
        record_id=compact["record_id"],
        source_record_key=compact["source_record_key"],
        status=status_name,
        total_score=int(compact["share_score"]),
        bucket_scores=bucket_scores,
        supported_mask=compact["supported_mask"],
        evaluable_mask=compact["evaluable_mask"],
        passed_mask=compact["passed_mask"],
        source_missing_mask=compact["source_missing_mask"],
        failed_mask=compact["failed_mask"],
        evidence_sha256=evidence_sha256,
        error_code=None,
    )
    return {
        "score_run_id": score_run_id,
        "record_id": compact["record_id"],
        "shard_index": shard_index,
        "source_record_key": compact["source_record_key"],
        "status": compact["status"],
        "total_score": int(compact["share_score"]),
        "stewardship_score": bucket_scores["S"],
        "harmonization_score": bucket_scores["H"],
        "access_score": bucket_scores["A"],
        "reusability_score": bucket_scores["R"],
        "engagement_score": bucket_scores["E"],
        "supported_mask": compact["supported_mask"],
        "evaluable_mask": compact["evaluable_mask"],
        "passed_mask": compact["passed_mask"],
        "source_missing_mask": compact["source_missing_mask"],
        "failed_mask": compact["failed_mask"],
        "evidence_ref": evidence_ref,
        "evidence_sha256": evidence_sha256,
        "score_digest": digest,
        "error_code": None,
        "error_ref": None,
    }


def _policy_failure_masks(repository_id: str) -> tuple[int, int]:
    executable = set(supported_signals(repository_id))
    policy_not_evaluable = set(not_evaluable_signals(repository_id))
    supported_mask = sum(
        1 << bit
        for bit, signal_id in enumerate(candidate_signal_ids())
        if signal_id in executable | policy_not_evaluable
    )
    failed_mask = sum(
        1 << bit
        for bit, signal_id in enumerate(candidate_signal_ids())
        if signal_id in executable
    )
    return supported_mask, failed_mask


def _failed_csv_row(
    *,
    score_run_id: str,
    shard_index: int,
    record_id: str,
    repository_id: str,
    error_code: str,
    error_ref: str,
) -> dict[str, Any]:
    supported_mask, failed_mask = _policy_failure_masks(repository_id)
    digest = build_score_digest(
        score_run_id=score_run_id,
        shard_index=shard_index,
        record_id=record_id,
        source_record_key=record_id,
        status="failed",
        total_score=None,
        bucket_scores=None,
        supported_mask=supported_mask,
        evaluable_mask=0,
        passed_mask=0,
        source_missing_mask=0,
        failed_mask=failed_mask,
        evidence_sha256=None,
        error_code=error_code,
    )
    return {
        "score_run_id": score_run_id,
        "record_id": record_id,
        "shard_index": shard_index,
        "source_record_key": record_id,
        "status": STATUS_CODES["failed"],
        "total_score": None,
        "stewardship_score": None,
        "harmonization_score": None,
        "access_score": None,
        "reusability_score": None,
        "engagement_score": None,
        "supported_mask": supported_mask,
        "evaluable_mask": 0,
        "passed_mask": 0,
        "source_missing_mask": 0,
        "failed_mask": failed_mask,
        "evidence_ref": None,
        "evidence_sha256": None,
        "score_digest": digest,
        "error_code": error_code,
        "error_ref": error_ref,
    }


def _csv_bytes(values: Sequence[Any]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["" if value is None else value for value in values])
    return buffer.getvalue().encode("utf-8")


def _write_csv_row(stream: BinaryIO, row: Mapping[str, Any]) -> None:
    stream.write(_csv_bytes([row[field] for field in CSV_FIELDS]))


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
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


def _require_sha256(value: str, field: str) -> None:
    if _SHA256.fullmatch(value) is None:
        raise BatchRunError(f"{field} must be a lowercase SHA-256 digest")


def _owned_paths(
    output: Path,
    manifest: Path,
    checkpoint: Path,
    dead_letter: Path,
    evidence: Optional[Path],
) -> tuple[Path, ...]:
    finals = [output, manifest, checkpoint, dead_letter]
    if evidence is not None:
        finals.append(evidence)
    return tuple(finals + [path.with_name(path.name + ".partial") for path in finals])


def _source_identity(value: Any, repository_id: str) -> Optional[str]:
    if not isinstance(value, Mapping):
        return None
    record_id = value.get("id")
    source_repository = value.get("repository")
    if not isinstance(record_id, str) or not record_id.strip():
        return None
    if not isinstance(source_repository, str) or not source_repository.strip():
        return None
    try:
        source_repository_id = repository_policy(source_repository)["id"]
    except NormalizedRecordError:
        return None
    if source_repository_id != repository_id:
        return None
    return record_id


def _checkpoint_document(
    *,
    run_signature: Mapping[str, Any],
    next_ordinal: int,
    previous_key: Optional[str],
    counts: Mapping[str, int],
    csv_bytes: int,
    dead_letter_bytes: int,
    evidence_bytes: int,
    evidence_rows: int,
) -> dict[str, Any]:
    return {
        "checkpoint_contract": {
            "name": CHECKPOINT_NAME,
            "version": CHECKPOINT_VERSION,
        },
        "run_signature": dict(run_signature),
        "next_ordinal": next_ordinal,
        "previous_key": previous_key,
        "counts": dict(counts),
        "safe_offsets": {
            "csv_bytes": csv_bytes,
            "dead_letter_bytes": dead_letter_bytes,
            "evidence_bytes": evidence_bytes,
        },
        "evidence_rows": evidence_rows,
    }


def _flush_and_checkpoint(
    *,
    streams: Sequence[BinaryIO],
    checkpoint_path: Path,
    document: Mapping[str, Any],
) -> None:
    for stream in streams:
        stream.flush()
        os.fsync(stream.fileno())
    _atomic_json(checkpoint_path, document)


def run_batch(
    *,
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    repository_id: str,
    score_run_id: str,
    shard_index: int,
    shard_count: int,
    partition_algorithm: str,
    expected_count: int,
    source_snapshot_ref: str,
    source_manifest_uri: str,
    source_manifest_sha256: str,
    eligibility_manifest_uri: str,
    eligibility_manifest_sha256: str,
    pledge_uri: str,
    pledge_version: str,
    pledge_sha256: str,
    input_format: str = "auto",
    lower_bound: Optional[str] = None,
    upper_bound: Optional[str] = None,
    checkpoint_path: Optional[Path] = None,
    dead_letter_path: Optional[Path] = None,
    evidence_path: Optional[Path] = None,
    evidence_limit: int = 0,
    checkpoint_every: int = 10_000,
    resume: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Score one complete, pre-sorted repository shard without corpus buffering."""

    policy = repository_policy(repository_id)
    repository_id = policy["id"]
    if not score_run_id.strip():
        raise BatchRunError("score_run_id is required")
    if shard_count < 1:
        raise BatchRunError("shard_count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise BatchRunError("shard_index must be from zero through shard_count - 1")
    if partition_algorithm not in {RANGE_SHARD_ALGORITHM, SHARD_ALGORITHM}:
        raise BatchRunError(
            "partition_algorithm must be predeclared-id-range-v1 "
            "or sha256-record-id-mod-v1"
        )
    if expected_count < 0:
        raise BatchRunError("expected_count must be non-negative")
    if checkpoint_every < 1:
        raise BatchRunError("checkpoint_every must be positive")
    if evidence_limit < 0 or evidence_limit > MAX_EVIDENCE_ROWS:
        raise BatchRunError(
            f"evidence_limit must be from 0 through {MAX_EVIDENCE_ROWS}"
        )
    if evidence_limit and evidence_path is None:
        raise BatchRunError("evidence_path is required when evidence_limit is positive")
    if evidence_path is not None and evidence_limit == 0:
        raise BatchRunError("evidence_limit must be positive when evidence_path is set")
    if resume and overwrite:
        raise BatchRunError("resume and overwrite are mutually exclusive")
    if not input_path.is_file():
        raise BatchRunError(f"input file does not exist: {input_path}")
    if (
        lower_bound is not None
        and upper_bound is not None
        and lower_bound >= upper_bound
    ):
        raise BatchRunError("lower_bound must sort before upper_bound")
    if _SEMVER.fullmatch(pledge_version) is None:
        raise BatchRunError("pledge_version must be valid semantic versioning")
    for field, value in (
        ("source_snapshot_ref", source_snapshot_ref),
        ("source_manifest_uri", source_manifest_uri),
        ("eligibility_manifest_uri", eligibility_manifest_uri),
        ("pledge_uri", pledge_uri),
    ):
        if not value.strip():
            raise BatchRunError(f"{field} is required")
    for field, digest in (
        ("source_manifest_sha256", source_manifest_sha256),
        ("eligibility_manifest_sha256", eligibility_manifest_sha256),
        ("pledge_sha256", pledge_sha256),
    ):
        _require_sha256(digest, field)

    checkpoint_path = checkpoint_path or output_path.with_suffix(
        output_path.suffix + ".checkpoint.json"
    )
    dead_letter_path = dead_letter_path or output_path.with_suffix(
        output_path.suffix + ".dead-letter.jsonl"
    )
    all_paths = _owned_paths(
        output_path,
        manifest_path,
        checkpoint_path,
        dead_letter_path,
        evidence_path,
    )
    resolved = [path.resolve() for path in all_paths]
    if len(set(resolved)) != len(resolved):
        raise BatchRunError(
            "output, manifest, checkpoint, dead-letter, and evidence paths must differ"
        )
    if input_path.resolve() in resolved:
        raise BatchRunError("input path may not be reused as an output path")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
    if evidence_path is not None:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)

    input_format = _detect_input_format(input_path, input_format)
    input_sha256 = _sha256_file(input_path)
    input_size = input_path.stat().st_size
    identity = adapter_identity()
    scorer = scorer_identity()
    run_signature = {
        "score_run_id": score_run_id,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "partition_algorithm": partition_algorithm,
        "repository_id": repository_id,
        "expected_count": expected_count,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "input_sha256": input_sha256,
        "input_size": input_size,
        "input_format": input_format,
        "adapter_sha256": identity["sha256"],
        "pledge_sha256": pledge_sha256,
        "evidence_limit": evidence_limit,
    }

    csv_partial = output_path.with_name(output_path.name + ".partial")
    dead_partial = dead_letter_path.with_name(dead_letter_path.name + ".partial")
    evidence_partial = (
        evidence_path.with_name(evidence_path.name + ".partial")
        if evidence_path is not None
        else None
    )

    empty_counts = {
        "input_records": 0,
        "terminal_rows": 0,
        "scored": 0,
        "unsupported": 0,
        "not_evaluable": 0,
        "failed": 0,
        "source_missing_records": 0,
        "dead_letter_rows": 0,
        "unkeyed_dead_letter_rows": 0,
    }
    if resume:
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BatchRunError(
                f"cannot resume without a valid checkpoint: {exc}"
            ) from exc
        if checkpoint.get("run_signature") != run_signature:
            raise BatchRunError(
                "checkpoint run signature does not match this invocation"
            )
        counts = dict(checkpoint["counts"])
        next_ordinal = int(checkpoint["next_ordinal"])
        previous_key = checkpoint.get("previous_key")
        evidence_rows = int(checkpoint.get("evidence_rows", 0))
        offsets = checkpoint["safe_offsets"]
        required_partials = [csv_partial, dead_partial]
        if evidence_partial is not None:
            required_partials.append(evidence_partial)
        if any(not path.is_file() for path in required_partials):
            raise BatchRunError("checkpoint partial output is missing")
        csv_stream = csv_partial.open("r+b")
        dead_stream = dead_partial.open("r+b")
        evidence_stream = evidence_partial.open("r+b") if evidence_partial else None
        csv_stream.truncate(int(offsets["csv_bytes"]))
        csv_stream.seek(0, os.SEEK_END)
        dead_stream.truncate(int(offsets["dead_letter_bytes"]))
        dead_stream.seek(0, os.SEEK_END)
        if evidence_stream is not None:
            evidence_stream.truncate(int(offsets["evidence_bytes"]))
            evidence_stream.seek(0, os.SEEK_END)
    else:
        if any(path.exists() for path in all_paths) and not overwrite:
            raise BatchRunError(
                "owned output path already exists; use --overwrite or --resume"
            )
        for path in all_paths:
            if path.exists():
                path.unlink()
        counts = dict(empty_counts)
        next_ordinal = 0
        previous_key = None
        evidence_rows = 0
        csv_stream = csv_partial.open("w+b")
        dead_stream = dead_partial.open("w+b")
        evidence_stream = evidence_partial.open("w+b") if evidence_partial else None
        csv_stream.write(_csv_bytes(CSV_FIELDS))

    streams: list[BinaryIO] = [csv_stream, dead_stream]
    if evidence_stream is not None:
        streams.append(evidence_stream)

    try:
        for unit in iter_source_units(input_path, input_format):
            if unit.ordinal < next_ordinal:
                continue
            if unit.ordinal != counts["input_records"]:
                raise BatchRunError(
                    "input record ordinal does not match checkpoint reconciliation"
                )
            counts["input_records"] += 1

            record_id = _source_identity(unit.value, repository_id)
            if record_id is not None:
                if lower_bound is not None and record_id < lower_bound:
                    raise BatchRunError(
                        f"record {record_id!r} is below shard lower bound"
                    )
                if upper_bound is not None and record_id >= upper_bound:
                    raise BatchRunError(
                        f"record {record_id!r} is at or above shard upper bound"
                    )
                if (
                    partition_algorithm == SHARD_ALGORITHM
                    and shard_index_for_id(record_id, shard_count) != shard_index
                ):
                    raise BatchRunError(
                        f"record {record_id!r} does not belong to hash shard "
                        f"{shard_index} of {shard_count}"
                    )
                if previous_key is not None and record_id <= previous_key:
                    raise BatchRunError(
                        "input must be strictly sorted and unique by source_record_key then record_id"
                    )
                previous_key = record_id

            error: Optional[Exception] = None
            compact: Optional[dict[str, Any]] = None
            if unit.parse_error is not None:
                error = NormalizedRecordError(unit.parse_error)
            else:
                try:
                    compact = score_normalized_record_compact(unit.value, repository_id)
                except NormalizedRecordError as exc:
                    error = exc

            if error is not None:
                counts["dead_letter_rows"] += 1
                dead_line = {
                    "ordinal": unit.ordinal,
                    "record_id": record_id,
                    "raw_sha256": unit.raw_sha256,
                    "error_code": "normalized_record_invalid",
                    "error_message": str(error),
                }
                dead_stream.write(canonical_json_line(dead_line))
                error_ref = f"{dead_letter_path.name}#ordinal={unit.ordinal}"
                if record_id is None:
                    counts["unkeyed_dead_letter_rows"] += 1
                    checkpoint_document = _checkpoint_document(
                        run_signature=run_signature,
                        next_ordinal=unit.ordinal + 1,
                        previous_key=previous_key,
                        counts=counts,
                        csv_bytes=csv_stream.tell(),
                        dead_letter_bytes=dead_stream.tell(),
                        evidence_bytes=(
                            evidence_stream.tell() if evidence_stream else 0
                        ),
                        evidence_rows=evidence_rows,
                    )
                    _flush_and_checkpoint(
                        streams=streams,
                        checkpoint_path=checkpoint_path,
                        document=checkpoint_document,
                    )
                    raise BatchRunError(
                        "malformed input lacks usable id/repository; shard is incomplete"
                    )
                csv_row = _failed_csv_row(
                    score_run_id=score_run_id,
                    shard_index=shard_index,
                    record_id=record_id,
                    repository_id=repository_id,
                    error_code="normalized_record_invalid",
                    error_ref=error_ref,
                )
                counts["failed"] += 1
            else:
                if compact is None:
                    raise BatchRunError("adapter returned no terminal result")
                evidence_ref = None
                evidence_sha256 = None
                if evidence_stream is not None and evidence_rows < evidence_limit:
                    canonical = adapt_normalized_record(unit.value, repository_id)
                    evidence_payload = canonical_json_line(canonical)
                    evidence_sha256 = hashlib.sha256(evidence_payload[:-1]).hexdigest()
                    canonical_compact = compact_score_row(canonical)
                    parity_fields = (
                        "status",
                        "share_score",
                        "supported_mask",
                        "evaluable_mask",
                        "passed_mask",
                        "source_missing_mask",
                        "failed_mask",
                    )
                    if (
                        any(
                            compact[field] != canonical_compact[field]
                            for field in parity_fields
                        )
                        or evidence_sha256
                        != canonical_compact["canonical_result_sha256"]
                    ):
                        raise BatchRunError(
                            "compact and canonical evidence paths are inconsistent"
                        )
                    evidence_rows += 1
                    evidence_ref = f"{evidence_path.name}#line={evidence_rows}"
                    evidence_stream.write(evidence_payload)
                csv_row = _successful_csv_row(
                    score_run_id=score_run_id,
                    shard_index=shard_index,
                    compact=compact,
                    evidence_ref=evidence_ref,
                    evidence_sha256=evidence_sha256,
                )
                status_name = _status_name(compact["status"])
                counts[status_name] += 1
                if compact["source_missing_mask"]:
                    counts["source_missing_records"] += 1

            _write_csv_row(csv_stream, csv_row)
            counts["terminal_rows"] += 1
            next_ordinal = unit.ordinal + 1
            if next_ordinal % checkpoint_every == 0:
                checkpoint_document = _checkpoint_document(
                    run_signature=run_signature,
                    next_ordinal=next_ordinal,
                    previous_key=previous_key,
                    counts=counts,
                    csv_bytes=csv_stream.tell(),
                    dead_letter_bytes=dead_stream.tell(),
                    evidence_bytes=(evidence_stream.tell() if evidence_stream else 0),
                    evidence_rows=evidence_rows,
                )
                _flush_and_checkpoint(
                    streams=streams,
                    checkpoint_path=checkpoint_path,
                    document=checkpoint_document,
                )

        final_checkpoint = _checkpoint_document(
            run_signature=run_signature,
            next_ordinal=next_ordinal,
            previous_key=previous_key,
            counts=counts,
            csv_bytes=csv_stream.tell(),
            dead_letter_bytes=dead_stream.tell(),
            evidence_bytes=(evidence_stream.tell() if evidence_stream else 0),
            evidence_rows=evidence_rows,
        )
        _flush_and_checkpoint(
            streams=streams,
            checkpoint_path=checkpoint_path,
            document=final_checkpoint,
        )
    finally:
        for stream in streams:
            stream.close()

    coverage_total = (
        counts["scored"]
        + counts["unsupported"]
        + counts["not_evaluable"]
        + counts["failed"]
    )
    if counts["input_records"] != expected_count:
        raise BatchRunError(
            f"expected {expected_count} records, observed {counts['input_records']}"
        )
    if counts["terminal_rows"] != expected_count or coverage_total != expected_count:
        raise BatchRunError("terminal coverage does not reconcile to expected_count")
    if counts["unkeyed_dead_letter_rows"]:
        raise BatchRunError("unkeyed dead letters prevent complete shard publication")

    os.replace(csv_partial, output_path)
    os.replace(dead_partial, dead_letter_path)
    if evidence_partial is not None and evidence_path is not None:
        os.replace(evidence_partial, evidence_path)

    artifact_sha256 = _sha256_file(output_path)
    dead_sha256 = _sha256_file(dead_letter_path)
    evidence_manifest = None
    if evidence_path is not None:
        evidence_manifest = {
            "uri": evidence_path.name,
            "sha256": _sha256_file(evidence_path),
            "row_count": evidence_rows,
            "byte_count": evidence_path.stat().st_size,
            "bounded_limit": evidence_limit,
        }
    manifest = {
        "manifest_contract": {
            "name": MANIFEST_NAME,
            "version": MANIFEST_VERSION,
        },
        "complete": True,
        "artifact_format": RECORD_SCORES_FORMAT,
        "score_run": {
            "score_run_id": score_run_id,
            "repository_id": repository_id,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "partition_algorithm": partition_algorithm,
            "shard_key": f"{partition_algorithm}:{shard_count}:{shard_index}",
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "expected_count": expected_count,
            "source_snapshot_ref": source_snapshot_ref,
        },
        "identity": {
            "source_schema": {
                "name": SOURCE_SCHEMA_NAME,
                "version": SOURCE_SCHEMA_VERSION,
                "sha256": SOURCE_SCHEMA_SHA256,
            },
            "source_manifest": {
                "uri": source_manifest_uri,
                "sha256": source_manifest_sha256,
            },
            "eligibility_manifest": {
                "uri": eligibility_manifest_uri,
                "sha256": eligibility_manifest_sha256,
            },
            "rubric": {
                "version": EXPECTED_RUBRIC_VERSION,
                "manifest_sha256": EXPECTED_MANIFEST_SHA256,
            },
            "result_contract": {
                "version": "1.0.0",
                "schema_sha256": RESULT_CONTRACT_FILE_SHA256,
            },
            "scorer": scorer,
            "adapter": identity,
            "policy": {
                "name": POLICY_NAME,
                "version": POLICY_VERSION,
                "sha256": POLICY_SHA256,
                "support_ceiling": policy["support_ceiling"],
            },
            "pledge": {
                "uri": pledge_uri,
                "version": pledge_version,
                "sha256": pledge_sha256,
            },
        },
        "input": {
            "uri": input_path.name,
            "format": input_format,
            "sha256": input_sha256,
            "byte_count": input_size,
            "row_count": counts["input_records"],
        },
        "artifact": {
            "uri": output_path.name,
            "format": RECORD_SCORES_FORMAT,
            "sha256": artifact_sha256,
            "row_count": counts["terminal_rows"],
            "byte_count": output_path.stat().st_size,
            "header": list(CSV_FIELDS),
            "encoding": "UTF-8",
            "csv_dialect": "RFC4180 with LF record separators",
            "sort_order": ["source_record_key", "record_id"],
        },
        "evidence": evidence_manifest,
        "dead_letter": {
            "uri": dead_letter_path.name,
            "sha256": dead_sha256,
            "row_count": counts["dead_letter_rows"],
            "byte_count": dead_letter_path.stat().st_size,
        },
        "counts": counts,
        "reconciliation": {
            "coverage_equation": (
                "expected_count = scored + unsupported + not_evaluable + failed"
            ),
            "expected_count": expected_count,
            "coverage_total": coverage_total,
            "sorted_unique": True,
            "valid": True,
        },
    }
    _atomic_json(manifest_path, manifest)
    checkpoint_path.unlink(missing_ok=True)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stream one sorted normalized production shard into exact "
            "record-scores-csv-v1 output."
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repository", choices=REPOSITORY_IDS, required=True)
    parser.add_argument("--score-run-id", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument(
        "--partition-algorithm",
        choices=(RANGE_SHARD_ALGORITHM, SHARD_ALGORITHM),
        required=True,
    )
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--source-snapshot-ref", required=True)
    parser.add_argument("--source-manifest-uri", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--eligibility-manifest-uri", required=True)
    parser.add_argument("--eligibility-manifest-sha256", required=True)
    parser.add_argument("--pledge-uri", required=True)
    parser.add_argument("--pledge-version", required=True)
    parser.add_argument("--pledge-sha256", required=True)
    parser.add_argument(
        "--input-format",
        choices=("auto", "jsonl", "records-json"),
        default="auto",
    )
    parser.add_argument("--lower-bound")
    parser.add_argument("--upper-bound")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dead-letter", type=Path)
    parser.add_argument("--evidence-output", type=Path)
    parser.add_argument("--evidence-limit", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        manifest = run_batch(
            input_path=args.input,
            output_path=args.output,
            manifest_path=args.manifest,
            repository_id=args.repository,
            score_run_id=args.score_run_id,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            partition_algorithm=args.partition_algorithm,
            expected_count=args.expected_count,
            source_snapshot_ref=args.source_snapshot_ref,
            source_manifest_uri=args.source_manifest_uri,
            source_manifest_sha256=args.source_manifest_sha256,
            eligibility_manifest_uri=args.eligibility_manifest_uri,
            eligibility_manifest_sha256=args.eligibility_manifest_sha256,
            pledge_uri=args.pledge_uri,
            pledge_version=args.pledge_version,
            pledge_sha256=args.pledge_sha256,
            input_format=args.input_format,
            lower_bound=args.lower_bound,
            upper_bound=args.upper_bound,
            checkpoint_path=args.checkpoint,
            dead_letter_path=args.dead_letter,
            evidence_path=args.evidence_output,
            evidence_limit=args.evidence_limit,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
            overwrite=args.overwrite,
        )
    except (
        OSError,
        BatchRunError,
        NormalizedProductionContractError,
        NormalizedRecordError,
    ) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "artifact_sha256": manifest["artifact"]["sha256"],
                "counts": manifest["counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = (
    "BatchRunError",
    "CSV_FIELDS",
    "RANGE_SHARD_ALGORITHM",
    "build_score_digest",
    "iter_source_units",
    "run_batch",
    "scorer_identity",
)
