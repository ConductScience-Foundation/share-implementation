"""Deterministic code-throughput benchmark for the production adapter.

This measures both the one-record Python API and the complete JSONL parse to
``record-scores-csv-v1`` path. Synthetic input generation is outside the timed
CLI interval; source hashing, parsing, scoring, CSV serialization, fsync, and
manifest reconciliation are inside it.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Optional, Sequence

from scoring.normalized_production_snapshot import score_normalized_record
from scoring.score_production_snapshot import run_batch
from scoring.shard_production_snapshot import SHARD_ALGORITHM


DIGEST = "a" * 64
DESCRIPTION = (
    "This deterministic benchmark record contains a substantive description "
    "with enough depositor-authored context to clear the fixed one-hundred-"
    "character threshold used by the normalized production adapter."
)


def _record(index: int) -> dict[str, Any]:
    return {
        "id": f"bench-{index:012d}",
        "repository": "zenodo",
        "doi": None,
        "pub_date": None,
        "title": None,
        "keywords": None,
        "description": DESCRIPTION,
        "access_right": "open",
        "embargo_date": None,
        "license_tag": "CC0",
        "funder_id": True,
        "versioning_available": True,
        "views": 100,
        "download_count": 20,
        "citation_count": 3,
    }


def _measure_api(record_count: int) -> dict[str, Any]:
    gc.collect()
    tracemalloc.start()
    started = time.perf_counter()
    score_total = 0.0
    for index in range(record_count):
        result, _ = score_normalized_record(_record(index), "zenodo")
        score_total += result["scoring"]["share_score"]
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "records": record_count,
        "seconds": elapsed,
        "records_per_second": record_count / elapsed,
        "peak_traced_bytes": peak,
        "score_checksum": score_total,
    }


def _write_jsonl(path: Path, record_count: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        for index in range(record_count):
            stream.write(
                json.dumps(
                    _record(index),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def _measure_cli(record_count: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="share2-benchmark-") as directory:
        root = Path(directory)
        input_path = root / "psql.jsonl"
        output_path = root / "scores.csv"
        manifest_path = root / "scores.manifest.json"
        _write_jsonl(input_path, record_count)

        gc.collect()
        tracemalloc.start()
        started = time.perf_counter()
        manifest = run_batch(
            input_path=input_path,
            output_path=output_path,
            manifest_path=manifest_path,
            repository_id="zenodo",
            score_run_id="benchmark-run",
            shard_index=0,
            shard_count=1,
            partition_algorithm=SHARD_ALGORITHM,
            expected_count=record_count,
            source_snapshot_ref="synthetic-benchmark",
            source_manifest_uri="synthetic-source-manifest.json",
            source_manifest_sha256=DIGEST,
            eligibility_manifest_uri="synthetic-eligibility-manifest.json",
            eligibility_manifest_sha256=DIGEST,
            pledge_uri="synthetic-zenodo-pledge.json",
            pledge_version="2.0.0-beta.1",
            pledge_sha256=DIGEST,
            input_format="jsonl",
            checkpoint_every=record_count + 1,
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if manifest["artifact"]["row_count"] != record_count:
            raise RuntimeError("benchmark artifact did not reconcile")
        return {
            "records": record_count,
            "seconds": elapsed,
            "records_per_second": record_count / elapsed,
            "peak_traced_bytes": peak,
            "input_bytes": input_path.stat().st_size,
            "csv_bytes": output_path.stat().st_size,
            "artifact_sha256": manifest["artifact"]["sha256"],
        }


def benchmark(record_count: int) -> dict[str, Any]:
    if record_count < 1:
        raise ValueError("record_count must be positive")
    return {
        "benchmark": "normalized-production-snapshot-throughput-v1",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "one_record_api": _measure_api(record_count),
        "jsonl_to_csv": _measure_cli(record_count),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=20_000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    print(json.dumps(benchmark(args.records), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
