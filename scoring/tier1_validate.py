"""Independent validator for Tier-1 ``record-scores-csv-v1`` artifacts.

The scorer (``tier1_score.py``) emits the release payload; this module proves
that payload is load-compatible with the production sidecar tables *and* is a
faithful encoding of the canonical ``share-score-result-1.0.0`` contract that
Agent 0's orchestrator composes and publishes.

It reuses the frozen backend primitives verbatim — it never reimplements the
digest, the masks, the shard partition, or the score result. For every row it:

  * reconstructs the 25 per-signal terminal states from the 5 CSV masks (the
    exact inverse of ``_masks_from_states``) and re-derives the masks from those
    states, so ``_masks_from_states`` re-checks every nesting invariant;
  * confirms ``shard_index_for_id`` (``sha256-record-id-mod-v1``) places the row
    in the shard it was written to, and that the row's ``shard_index`` agrees;
  * confirms ``status == terminal_status_code(masks)``;
  * confirms ``total_score == 4 * popcount(passed_mask)`` and that the five
    per-bucket columns re-derive from the states and sum to the total;
  * recomputes ``score_digest`` via ``build_score_digest`` and matches it;
  * rebuilds the canonical ``share-score-result-1.0.0`` from the reconstructed
    states (``build_canonical_result`` runs its own full validation) and
    confirms its ``share_score`` equals the CSV ``total_score`` and every
    per-signal ``state`` matches — the CSV<->contract equivalence Agent 0 relies
    on.

Then per repo it verifies each shard's sha256/byte_count/row_count against the
committed manifest, header parity with ``CSV_FIELDS``, unique record ids, and
the reconciliation ``input = scored + unsupported + not_evaluable + failed +
dead_letter``.

Read-only. Streams row by row (RAM-safe on 32 GB even for the 73M OpenAIRE run).
The full canonical cross-check runs on every row of small repos and on a
deterministic sample of large ones (``--canonical-sample``); the cheap invariants
run on every row regardless.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Optional

from .normalized_production_snapshot import (
    STATUS_CODES,
    _masks_from_states,
    terminal_status_code,
)
from .interpretability import (
    EVIDENCE_CONTRACT_NAME,
    EVIDENCE_CONTRACT_VERSION,
    EVIDENCE_SCHEMA_FILE_SHA256,
    RUBRIC_VERSION as BETA2_RUBRIC_VERSION,
    load_beta2_rubric,
    validate_evidence_bundle,
)
from .result_contract import (
    RESULT_CONTRACT_FILE_SHA256,
    build_canonical_result,
    verify_result_contract_schema,
)
from .score_production_snapshot import CSV_FIELDS, build_score_digest
from .shard_production_snapshot import shard_index_for_id
from .share2_candidate import candidate_signal_ids, load_candidate_manifest

SIGNAL_IDS = candidate_signal_ids()
_STATUS_NAME = {code: name for name, code in STATUS_CODES.items()}
_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "contracts" / "share-score-result-1.0.0.json"


class ValidationError(RuntimeError):
    """A Tier-1 record-scores artifact violates the release contract."""


def _popcount(value: int) -> int:
    return bin(value).count("1")


def _states_from_masks(
    supported: int, evaluable: int, passed: int, source_missing: int, failed: int
) -> "OrderedDict[str, str]":
    """Exact inverse of ``_masks_from_states``: 5 masks -> 25 terminal states.

    Every state maps to a unique combination of the five mask bits, so the
    reconstruction is total and lossless:
      unsupported     -> in no mask
      not_evaluable   -> supported only
      source_missing  -> supported + source_missing
      failed          -> supported + failed
      absent          -> supported + evaluable
      present         -> supported + evaluable + passed
    """
    states: "OrderedDict[str, str]" = OrderedDict()
    for bit, sid in enumerate(SIGNAL_IDS):
        flag = 1 << bit
        if not supported & flag:
            states[sid] = "unsupported"
        elif failed & flag:
            states[sid] = "failed"
        elif source_missing & flag:
            states[sid] = "source_missing"
        elif passed & flag:
            states[sid] = "present"
        elif evaluable & flag:
            states[sid] = "absent"
        else:
            states[sid] = "not_evaluable"
    return states


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, lineterminator="\n")
        header = next(reader, None)
        if header != list(CSV_FIELDS):
            raise ValidationError(f"{path.name}: header != CSV_FIELDS")
        for values in reader:
            if len(values) != len(CSV_FIELDS):
                raise ValidationError(f"{path.name}: row has {len(values)} fields")
            yield dict(zip(CSV_FIELDS, values))


def _check_row(
    row: dict[str, str],
    *,
    shard_index: int,
    shard_count: int,
    manifest: Any,
    do_canonical: bool,
) -> str:
    """Validate one CSV row; return its terminal status name."""
    rid = row["record_id"]
    supported = int(row["supported_mask"])
    evaluable = int(row["evaluable_mask"])
    passed = int(row["passed_mask"])
    source_missing = int(row["source_missing_mask"])
    failed = int(row["failed_mask"])

    states = _states_from_masks(supported, evaluable, passed, source_missing, failed)
    # Re-derive the masks from the reconstructed states. This re-runs every
    # nesting invariant in _masks_from_states AND proves the inversion is exact.
    rebuilt = _masks_from_states(states)
    if (
        rebuilt["supported_mask"] != supported
        or rebuilt["evaluable_mask"] != evaluable
        or rebuilt["passed_mask"] != passed
        or rebuilt["source_missing_mask"] != source_missing
        or rebuilt["failed_mask"] != failed
    ):
        raise ValidationError(f"{rid}: masks not self-consistent under state inversion")

    # Shard membership: the partition must place this id in this shard, and the
    # row's own shard_index column must agree.
    if shard_index_for_id(rid, shard_count) != shard_index:
        raise ValidationError(f"{rid}: sha256-mod partition != shard {shard_index}")
    if int(row["shard_index"]) != shard_index:
        raise ValidationError(f"{rid}: shard_index column != {shard_index}")

    # Status.
    status_code = terminal_status_code(rebuilt)
    if int(row["status"]) != status_code:
        raise ValidationError(f"{rid}: status {row['status']} != {status_code}")

    # Score math: total == 4*popcount(passed); buckets re-derive and sum.
    total = int(row["total_score"])
    if total != 4 * _popcount(passed):
        raise ValidationError(f"{rid}: total {total} != 4*popcount(passed)")
    bucket = {b: 0 for b in "SHARE"}
    for sid, state in states.items():
        if state == "present":
            bucket[sid[0]] += 4
    csv_bucket = {
        "S": int(row["stewardship_score"]),
        "H": int(row["harmonization_score"]),
        "A": int(row["access_score"]),
        "R": int(row["reusability_score"]),
        "E": int(row["engagement_score"]),
    }
    if csv_bucket != bucket:
        raise ValidationError(f"{rid}: bucket columns {csv_bucket} != derived {bucket}")
    if sum(bucket.values()) != total:
        raise ValidationError(f"{rid}: bucket sum != total")

    # Digest recomputes deterministically from the reused primitive.
    evidence_sha256 = row["evidence_sha256"] or None
    evidence_ref = row["evidence_ref"] or None
    if (evidence_sha256 is None) != (evidence_ref is None):
        raise ValidationError(f"{rid}: evidence_ref and evidence_sha256 must be paired")
    if evidence_sha256 is not None and f"sha256={evidence_sha256}" not in evidence_ref:
        raise ValidationError(f"{rid}: evidence_ref does not bind evidence_sha256")

    digest = build_score_digest(
        score_run_id=row["score_run_id"], shard_index=shard_index, record_id=rid,
        source_record_key=row["source_record_key"], status=_STATUS_NAME[status_code],
        total_score=total, bucket_scores=bucket, supported_mask=supported,
        evaluable_mask=evaluable, passed_mask=passed,
        source_missing_mask=source_missing, failed_mask=failed,
        evidence_sha256=evidence_sha256, error_code=row["error_code"] or None,
    )
    if digest != row["score_digest"]:
        raise ValidationError(f"{rid}: score_digest mismatch")

    # CSV <-> share-score-result-1.0.0 equivalence: rebuild the canonical result
    # from the reconstructed states (build_canonical_result runs its own full
    # contract validation) and confirm the published score matches the CSV.
    if do_canonical:
        result = build_canonical_result(
            {"record_id": rid, "repository_id": row.get("repository_id") or None,
             "signals": dict(states), "reported_unscored": {}},
            manifest=manifest, producer_name="tier1-validate", producer_version="0.3.0",
        )
        if result["scoring"]["share_score"] != float(total):
            raise ValidationError(f"{rid}: canonical share_score != CSV total")
        for sig in result["signals"]:
            if sig["state"] != states[sig["id"]]:
                raise ValidationError(f"{rid}: canonical state {sig['id']} diverges")

    return _STATUS_NAME[status_code]


def validate_repo(out_dir: Path, *, canonical_sample: int = 100_000) -> dict[str, Any]:
    """Validate every shard + manifest for one repo. Raises on any violation."""
    manifests = list(out_dir.glob("*.record-scores-manifest.json"))
    if len(manifests) != 1:
        raise ValidationError(f"{out_dir}: expected exactly one manifest, found {len(manifests)}")
    man = json.loads(manifests[0].read_text(encoding="utf-8"))
    repo = man["repo"]
    shard_count = man["shard_count"]
    if man["csv_header"] != list(CSV_FIELDS):
        raise ValidationError(f"{repo}: manifest csv_header != CSV_FIELDS")

    rubric_version = man["rubric_version"]
    if rubric_version == BETA2_RUBRIC_VERSION:
        rubric_manifest = load_beta2_rubric()
        supports_canonical_result_v1 = False
    elif rubric_version == "2.0.0-beta.1":
        rubric_manifest = load_candidate_manifest()
        supports_canonical_result_v1 = True
    else:
        raise ValidationError(f"{repo}: unsupported rubric version {rubric_version!r}")
    total_rows = sum(s["row_count"] for s in man["shards"])
    do_all_canonical = total_rows <= canonical_sample
    canonical_stride = max(1, total_rows // canonical_sample) if total_rows else 1

    tally = {"scored": 0, "unsupported": 0, "not_evaluable": 0, "failed": 0}
    seen_ids: set[str] = set()
    canonical_checked = 0
    ordinal = 0
    evidence_manifest = man.get("evidence")
    evidence_by_shard: dict[int, dict[str, Any]] = {}
    if rubric_version == BETA2_RUBRIC_VERSION:
        expected_contract = {
            "name": EVIDENCE_CONTRACT_NAME,
            "version": EVIDENCE_CONTRACT_VERSION,
            "schema_sha256": EVIDENCE_SCHEMA_FILE_SHA256,
        }
        if not isinstance(evidence_manifest, dict) or evidence_manifest.get("contract") != expected_contract:
            raise ValidationError(f"{repo}: evidence contract identity mismatch")
        evidence_by_shard = {
            item["shard_index"]: item for item in evidence_manifest.get("sidecars", [])
        }
        if set(evidence_by_shard) != set(range(shard_count)):
            raise ValidationError(f"{repo}: evidence sidecar partition is incomplete")

    for meta in man["shards"]:
        # A record ID has exactly one deterministic shard. Clearing here keeps
        # duplicate detection bounded by the largest shard instead of retaining
        # all 76M production IDs; _check_row separately proves shard placement.
        seen_ids.clear()
        shard_path = out_dir / meta["uri"]
        if not shard_path.exists():
            raise ValidationError(f"{repo}: shard {meta['uri']} missing on disk")
        if shard_path.stat().st_size != meta["byte_count"]:
            raise ValidationError(f"{repo}: {meta['uri']} byte_count mismatch")
        digest = _sha256_file(shard_path)
        if digest != meta["sha256"]:
            raise ValidationError(f"{repo}: {meta['uri']} sha256 mismatch")

        evidence_stream = None
        evidence_rows_here = 0
        evidence_meta = evidence_by_shard.get(meta["shard_index"])
        if evidence_meta is not None:
            evidence_path = out_dir / evidence_meta["uri"]
            if not evidence_path.exists():
                raise ValidationError(f"{repo}: evidence sidecar {evidence_meta['uri']} is missing")
            if evidence_path.stat().st_size != evidence_meta["byte_count"]:
                raise ValidationError(f"{repo}: {evidence_meta['uri']} byte_count mismatch")
            if _sha256_file(evidence_path) != evidence_meta["sha256"]:
                raise ValidationError(f"{repo}: {evidence_meta['uri']} sha256 mismatch")
            evidence_stream = evidence_path.open("rb")

        rows_here = 0
        try:
            for row in _read_rows(shard_path):
                do_canonical = supports_canonical_result_v1 and (
                    do_all_canonical or (ordinal % canonical_stride == 0)
                )
                status = _check_row(
                    row, shard_index=meta["shard_index"], shard_count=shard_count,
                    manifest=rubric_manifest, do_canonical=do_canonical,
                )
                tally[status] += 1
                if do_canonical:
                    canonical_checked += 1
                rid = row["record_id"]
                if rid in seen_ids:
                    raise ValidationError(f"{repo}: duplicate record_id {rid}")
                seen_ids.add(rid)

                evidence_sha256 = row["evidence_sha256"] or None
                if evidence_sha256 is not None:
                    if evidence_stream is None:
                        raise ValidationError(f"{rid}: score row has no evidence sidecar")
                    line = evidence_stream.readline()
                    if not line or not line.endswith(b"\n"):
                        raise ValidationError(f"{rid}: missing canonical evidence JSONL row")
                    payload = line[:-1]
                    if hashlib.sha256(payload).hexdigest() != evidence_sha256:
                        raise ValidationError(f"{rid}: evidence payload digest mismatch")
                    try:
                        bundle = json.loads(payload)
                        validate_evidence_bundle(bundle)
                    except Exception as exc:
                        raise ValidationError(f"{rid}: invalid evidence bundle: {exc}") from exc
                    if bundle["record_id"] != rid:
                        raise ValidationError(f"{rid}: evidence record_id mismatch")
                    expected_ref = f"{evidence_meta['uri']}#sha256={evidence_sha256}"
                    if row["evidence_ref"] != expected_ref:
                        raise ValidationError(f"{rid}: evidence_ref mismatch")
                    evidence_rows_here += 1

                rows_here += 1
                ordinal += 1
            if evidence_stream is not None and evidence_stream.read(1):
                raise ValidationError(f"{repo}: unreferenced evidence rows remain")
        finally:
            if evidence_stream is not None:
                evidence_stream.close()
        if rows_here != meta["row_count"]:
            raise ValidationError(
                f"{repo}: {meta['uri']} has {rows_here} rows, manifest says {meta['row_count']}")
        if evidence_meta is not None and evidence_rows_here != evidence_meta["row_count"]:
            raise ValidationError(
                f"{repo}: {evidence_meta['uri']} has {evidence_rows_here} referenced rows, "
                f"manifest says {evidence_meta['row_count']}"
            )

    # Reconcile the live tally against the committed manifest counts.
    counts = man["counts"]
    for status, n in tally.items():
        if counts.get(status) != n:
            raise ValidationError(f"{repo}: {status} live {n} != manifest {counts.get(status)}")
    dead = counts["dead_letter_rows"]
    if tally["scored"] + tally["unsupported"] + tally["not_evaluable"] + tally["failed"] + dead != counts["input_records"]:
        raise ValidationError(f"{repo}: reconciliation input != scored+unsup+not_eval+failed+dead")
    if evidence_manifest is not None:
        live_evidence_rows = sum(item["row_count"] for item in evidence_by_shard.values())
        if evidence_manifest.get("row_count") != live_evidence_rows:
            raise ValidationError(f"{repo}: evidence row_count does not reconcile")

    return {
        "repo": repo, "shards": shard_count, "rows": sum(tally.values()),
        "tally": tally, "dead_letter": dead, "canonical_checked": canonical_checked,
        "canonical_full": supports_canonical_result_v1 and do_all_canonical,
        "reconciled": True,
    }


def _assert_contract_pinned() -> None:
    """The contract we cross-check against must be the pinned 1.0.0 bytes."""
    if not _CONTRACT_PATH.exists():
        raise ValidationError(f"missing result contract at {_CONTRACT_PATH}")
    verify_result_contract_schema(_CONTRACT_PATH.read_bytes())  # raises unless sha == pinned


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate Tier-1 record-scores-csv-v1 artifacts.")
    p.add_argument("out_dirs", type=Path, nargs="+",
                   help="one or more scores/<repo> dirs (each holds a manifest + shards)")
    p.add_argument("--canonical-sample", type=int, default=100_000,
                   help="rows <= this per repo get a full canonical cross-check; larger repos are sampled")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    _assert_contract_pinned()
    ok = True
    for out_dir in args.out_dirs:
        try:
            summary = validate_repo(out_dir, canonical_sample=args.canonical_sample)
            print("PASS " + json.dumps(summary, sort_keys=True))
        except Exception as exc:  # noqa: BLE001 - report every repo, don't abort the batch
            ok = False
            print(f"FAIL {out_dir}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
