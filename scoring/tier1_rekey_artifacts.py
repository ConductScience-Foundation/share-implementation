"""Re-key completed beta2 score artifacts for a freshly registered score run.

The score-run ID participates in every record digest. This tool therefore
rewrites only that identity and the corresponding digest, retaining the
validated record identity, terminal state, score masks, and evidence pointers.
It is a preparation step: it does not publish a score release.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from .normalized_production_snapshot import STATUS_CODES
from .score_production_snapshot import CSV_FIELDS, build_score_digest


STATUS_NAMES = {value: key for key, value in STATUS_CODES.items()}
EXPECTED_CONTRACT = {"name": "tier1-record-scores-manifest", "version": "2.0.0"}


class RekeyError(RuntimeError):
    """The input artifact cannot safely be re-keyed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_run_id(value: str) -> str:
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise RekeyError("score run ID must be a UUID") from exc
    if str(parsed) != value:
        raise RekeyError("score run ID must use canonical lowercase UUID form")
    return value


def optional_int(value: str) -> int | None:
    return int(value) if value != "" else None


def score_digest(row: Mapping[str, str], score_run_id: str) -> str:
    try:
        status = STATUS_NAMES[int(row["status"])]
    except (KeyError, ValueError) as exc:
        raise RekeyError(f"invalid terminal status for {row.get('record_id')!r}") from exc
    bucket_values = [
        optional_int(row[name])
        for name in (
            "stewardship_score",
            "harmonization_score",
            "access_score",
            "reusability_score",
            "engagement_score",
        )
    ]
    bucket_scores = None
    if any(value is not None for value in bucket_values):
        if any(value is None for value in bucket_values):
            raise RekeyError(f"partial bucket scores for {row.get('record_id')!r}")
        bucket_scores = dict(zip(("S", "H", "A", "R", "E"), bucket_values))
    return build_score_digest(
        score_run_id=score_run_id,
        shard_index=int(row["shard_index"]),
        record_id=row["record_id"],
        source_record_key=row["source_record_key"],
        status=status,
        total_score=optional_int(row["total_score"]),
        bucket_scores=bucket_scores,
        supported_mask=int(row["supported_mask"]),
        evaluable_mask=int(row["evaluable_mask"]),
        passed_mask=int(row["passed_mask"]),
        source_missing_mask=int(row["source_missing_mask"]),
        failed_mask=int(row["failed_mask"]),
        evidence_sha256=row["evidence_sha256"] or None,
        error_code=row["error_code"] or None,
    )


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def rekey_artifact(
    source_dir: Path,
    output_dir: Path,
    score_run_id: str,
) -> dict[str, Any]:
    """Rewrite a completed artifact directory and return its new manifest."""

    score_run_id = require_run_id(score_run_id)
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    manifests = sorted(source_dir.glob("*.record-scores-manifest.json"))
    if len(manifests) != 1:
        raise RekeyError("source directory must contain exactly one score manifest")
    source_manifest_path = manifests[0]
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_contract") != EXPECTED_CONTRACT:
        raise RekeyError("source manifest contract is not tier1-record-scores-manifest/2.0.0")
    if manifest.get("artifact_format") != "record-scores-csv-v1":
        raise RekeyError("source artifact format is not record-scores-csv-v1")
    if manifest.get("csv_header") != list(CSV_FIELDS):
        raise RekeyError("source CSV header differs from the backend contract")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise RekeyError("source manifest has no shards")

    output_dir.mkdir(parents=True, exist_ok=True)
    updated_shards: list[dict[str, Any]] = []
    observed_counts = {name: 0 for name in STATUS_NAMES.values()}
    row_total = 0
    for shard in shards:
        if not isinstance(shard, dict):
            raise RekeyError("invalid shard manifest entry")
        shard_index = shard.get("shard_index")
        uri = shard.get("uri")
        if not isinstance(shard_index, int) or not isinstance(uri, str):
            raise RekeyError("shard identity is invalid")
        source_csv = source_dir / uri
        destination_csv = output_dir / uri
        if not source_csv.is_file():
            raise RekeyError(f"missing source CSV {source_csv}")
        temporary = destination_csv.with_name(f".{destination_csv.name}.tmp")
        with (
            source_csv.open("r", encoding="utf-8", newline="") as source,
            temporary.open("w", encoding="utf-8", newline="") as destination,
        ):
            reader = csv.DictReader(source, strict=True)
            if reader.fieldnames != list(CSV_FIELDS):
                raise RekeyError(f"CSV header differs in {source_csv.name}")
            writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                if row.get("shard_index") != str(shard_index):
                    raise RekeyError(f"wrong shard index in {source_csv.name}")
                row["score_run_id"] = score_run_id
                row["score_digest"] = score_digest(row, score_run_id)
                writer.writerow(row)
                observed_counts[STATUS_NAMES[int(row["status"])]] += 1
                row_total += 1
        os.replace(temporary, destination_csv)
        updated_shards.append(
            {
                **shard,
                "byte_count": destination_csv.stat().st_size,
                "sha256": sha256_file(destination_csv),
            }
        )

    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise RekeyError("source manifest counts are invalid")
    if (
        row_total != counts.get("terminal_rows")
        or row_total != counts.get("input_records")
        or any(observed_counts[name] != counts.get(name) for name in observed_counts)
        or counts.get("failed") != 0
    ):
        raise RekeyError("source coverage differs while re-keying")

    evidence = manifest.get("evidence", {})
    for sidecar in evidence.get("sidecars", []) if isinstance(evidence, dict) else []:
        if not isinstance(sidecar, dict) or not isinstance(sidecar.get("uri"), str):
            raise RekeyError("evidence sidecar identity is invalid")
        link_or_copy(source_dir / sidecar["uri"], output_dir / sidecar["uri"])
    dead_letter = manifest.get("dead_letter", {})
    if isinstance(dead_letter, dict) and isinstance(dead_letter.get("uri"), str):
        link_or_copy(source_dir / dead_letter["uri"], output_dir / dead_letter["uri"])

    updated = {**manifest, "score_run_id": score_run_id, "shards": updated_shards}
    output_manifest = output_dir / source_manifest_path.name
    output_manifest.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-run-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = rekey_artifact(args.source_dir, args.output_dir, args.score_run_id)
    except (OSError, ValueError, RekeyError) as exc:
        print(f"SHARE 2 artifact re-key failed: {exc}")
        return 1
    print(json.dumps({"repo": manifest["repo"], "scoreRunId": manifest["score_run_id"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
