"""Tier-1 per-record score artifacts (Executor build item #1).

Emits the release payload the DB load needs: one ``record-scores-csv-v1`` row
per record — ``record_id, status, total_score, bucket_scores{S,H,A,R,E},
supportedMask, evaluableMask, passedMask, sourceMissingMask, failedMask`` — for
every Tier-1 repo, sharded by ``sha256-record-id-mod-v1`` so OpenAIRE (73M) is
never a single monster CSV.

This module does NOT reimplement the emitter. It reuses the frozen backend
primitives verbatim so the artifacts stay load-compatible with the production
sidecar tables:

  * ``_masks_from_states``   — the 5 terminal-state masks + nesting invariants
  * ``terminal_status_code`` — scored / unsupported / not_evaluable / failed
  * ``build_score_digest``   — matches backend ``buildScoreDigest`` exactly
  * ``CSV_FIELDS``           — the record-scores-csv-v1 column order
  * ``shard_index_for_id``   — the sha256-record-id-mod-v1 partition
  * ``candidate_signal_ids`` — the frozen 25-signal bit order

What is NEW here (and only here) is the *audited signal mapping* from the RICH
Tier-1 snapshots to the 25 terminal states, following Agent 6's provenance
verdicts exactly. The frozen normalized-production policy cannot express these
sets (it was built for the thin flattened corpus), so scoring is repo-specific,
but every downstream byte flows through the reused primitives above.

Read-only over the snapshots; streams in bounded batches (RAM-safe on 32 GB).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import csv
import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import duckdb

from .interpretability import (
    EVIDENCE_CONTRACT_NAME,
    EVIDENCE_CONTRACT_VERSION,
    EVIDENCE_SCHEMA_FILE_SHA256,
    MAP_FILE_SHA256,
    MAP_SEMANTIC_SHA256,
    MAP_VERSION,
    RUBRIC_FILE_SHA256,
    RUBRIC_SEMANTIC_SHA256,
    RuleDecision,
    build_evidence_bundle,
)
from .normalized_production_snapshot import (
    STATUS_CODES,
    _masks_from_states,
    terminal_status_code,
)
from .score_production_snapshot import CSV_FIELDS, build_score_digest
from .shard_production_snapshot import SHARD_ALGORITHM, shard_index_for_id
from .share2_candidate import EXPECTED_RUBRIC_VERSION, candidate_signal_ids

SIGNAL_IDS = candidate_signal_ids()
R_SIGNALS = frozenset({"R1", "R2", "R3", "R4", "R5"})
_STATUS_NAME = {code: name for name, code in STATUS_CODES.items()}
UNSUPPORTED_RECORD_REASONS = frozenset(
    {"native_key_absent_from_rich_harvest", "repository_unsupported"}
)

# Canonical share_evidence: signal -> column whose non-null presence proves the
# signal. NULL in a supported column is source_missing (per the release
# contract's NULL semantics), never a fabricated absence.
CANON_COL = {
    "S1": "geographic", "S2": "temporal", "S3": "contributors", "S4": "subjects",
    "S5": "ethics", "H1": "methods", "H2": "contributor_orcid", "H3": "org_pid",
    "H4": "references", "H5": "description", "A1": "access_status", "A2": "license",
    "A3": "license", "A4": "access_status", "A5": "formats",
    "E1": "related_publication", "E2": "related_data", "E3": "funding",
    "E4": "version", "E5": "community_standard",
}


# --------------------------------------------------------------------------- #
# presence helpers
# --------------------------------------------------------------------------- #
_EMPTY_TEXT = {"", "[]", "{}", "null", "none"}


def _present(value: Any) -> bool:
    """True when a raw snapshot value carries evidence (non-empty)."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    if isinstance(value, str):
        return value.strip().lower() not in _EMPTY_TEXT
    return True  # finite numbers etc.


def _license_present(value: Any) -> bool:
    """A real machine-readable license, excluding Zenodo's 'notspecified'."""
    if not _present(value):
        return False
    return str(value).strip().lower() != "notspecified"


# --------------------------------------------------------------------------- #
# per-repo state builders: return an OrderedDict signal_id -> terminal state
# in the exact 25-signal bit order.
# --------------------------------------------------------------------------- #
def _blank_states() -> "OrderedDict[str, str]":
    return OrderedDict((sid, "unsupported") for sid in SIGNAL_IDS)


def canonical_states(row: Mapping[str, Any], supported: frozenset) -> "OrderedDict[str, str]":
    """Canonical share_evidence rule: captured non-R signal, column non-null =>
    present; NULL => source_missing; everything else unsupported."""
    states = _blank_states()
    for sid in SIGNAL_IDS:
        if sid in R_SIGNALS or sid not in supported:
            continue
        col = CANON_COL.get(sid)
        if col is None:
            continue
        states[sid] = "present" if _present(row.get(col)) else "source_missing"
    return states


# Agent 6 OpenAIRE verdict (audit/OpenAIRE.provenance.json):
#   supported (observed presence): S4, H5, A1, A2/A3, A5
#   not_evaluable (importer mismap / default): S3, S1, E4
#   S4/H5 false = evaluable_absent; A1/A2/A3/A5 null = source_missing.
# S3 (has_contributors) is an importer mismap -> crediting it fabricates
# evidence, so it is NOT supported (diverges from the stale supported list in
# tier1_compose.py; the compose scored COUNT is unaffected because H5 is
# non-null for every record).
_OPENAIRE_NOT_EVALUABLE = frozenset({"S1", "S3", "E4"})


def openaire_states(row: Mapping[str, Any]) -> "OrderedDict[str, str]":
    states = _blank_states()
    states["S4"] = "present" if row.get("has_subjects") is True else "absent"
    states["H5"] = "present" if row.get("has_descriptions") is True else "absent"
    states["A1"] = "present" if _present(row.get("best_access_right_label")) else "source_missing"
    states["A2"] = "present" if _present(row.get("license")) else "source_missing"
    states["A3"] = states["A2"]
    states["A5"] = "present" if _present(row.get("formats")) else "source_missing"
    for sid in _OPENAIRE_NOT_EVALUABLE:
        states[sid] = "not_evaluable"
    return states


# Agent 6 Zenodo verdict (audit/Zenodo.provenance.json): complete harvest, every
# presence boolean is observed -> all supported signals get evaluable_absent
# semantics (observed empty = absent, never source_missing). Mapping traps:
#   S4 <- keywords (NOT the subjects boolean)
#   S3 <- authors  (NOT the contributors boolean)
#   S2 <- dates    (NOT publication_date)
#   E1 <- related_identifiers ; E2 <- related_identifiers OR supplement_tie
def zenodo_states(row: Mapping[str, Any]) -> "OrderedDict[str, str]":
    states = _blank_states()

    def pa(flag: bool) -> str:
        return "present" if flag else "absent"

    states["S1"] = pa(row.get("locations") is True)
    states["S2"] = pa(row.get("dates") is True)
    states["S3"] = pa(_present(row.get("authors")))
    states["S4"] = pa(_present(row.get("keywords")))
    states["H1"] = pa(_present(row.get("method")))
    states["H4"] = pa(_present(row.get("reference")))
    states["H5"] = pa(_present(row.get("description")))
    states["A1"] = pa(_present(row.get("access_right")))
    states["A2"] = pa(_license_present(row.get("license_id")))
    states["A3"] = states["A2"]
    states["E1"] = pa(row.get("related_identifiers") is True)
    states["E2"] = pa(row.get("related_identifiers") is True or row.get("supplement_tie") is True)
    states["E3"] = pa(row.get("grants") is True)
    states["E4"] = pa(_present(row.get("version")))
    return states


# --------------------------------------------------------------------------- #
# repo registry
# --------------------------------------------------------------------------- #
class RepoScorer:
    def __init__(self, *, kind: str, id_col: str, columns: list[str],
                 builder: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                 policy_version: str = "1.0.0", emit_evidence: bool = False,
                 rubric_version: str = EXPECTED_RUBRIC_VERSION,
                 supported_signals: Optional[frozenset[str]] = None,
                 policy_sha256: Optional[str] = None):
        self.kind = kind
        self.id_col = id_col
        self.columns = columns
        self.builder = builder
        self.policy_version = policy_version
        self.emit_evidence = emit_evidence
        self.rubric_version = rubric_version
        self.supported_signals = supported_signals or frozenset()
        self.policy_sha256 = policy_sha256


def canonical_scorer(id_col: str, captured: list[str]) -> RepoScorer:
    supported = frozenset(s for s in captured if s not in R_SIGNALS and s in CANON_COL)
    cols = sorted({CANON_COL[s] for s in supported})
    return RepoScorer(
        kind="canonical", id_col=id_col, columns=cols,
        builder=lambda row: canonical_states(row, supported),
    )


# EDI (audit/receipt): pre-scored binary signal flags over COMPLETE EML metadata.
# Every record is evaluable -> a 0 is an observed absence (evaluable_absent),
# never source_missing. Flag column name == signal id (R*p columns are the R
# provenance flags, decoupled to 0.3.0). record_id = packageid (native id).
def edi_states(row: Mapping[str, Any], supported: frozenset) -> "OrderedDict[str, str]":
    states = _blank_states()
    for sid in SIGNAL_IDS:
        if sid in supported:
            states[sid] = "present" if row.get(sid) in (1, True) else "absent"
    return states


def edi_scorer(captured: list[str], available: frozenset) -> RepoScorer:
    supported = frozenset(s for s in captured if s not in R_SIGNALS and s in available)
    return RepoScorer(
        kind="edi", id_col="packageid", columns=sorted(supported),
        builder=lambda row: edi_states(row, supported),
    )


OPENAIRE_SCORER = RepoScorer(
    kind="openaire", id_col="id",
    columns=["has_subjects", "has_descriptions", "best_access_right_label", "license", "formats"],
    builder=openaire_states,
)
ZENODO_SCORER = RepoScorer(
    kind="zenodo", id_col="doi",
    columns=["access_right", "license_id", "keywords", "description", "version",
             "reference", "method", "authors", "related_identifiers",
             "supplement_tie", "dates", "locations", "grants"],
    builder=zenodo_states,
)


# --------------------------------------------------------------------------- #
# CSV row assembly (reuses CSV_FIELDS + build_score_digest verbatim)
# --------------------------------------------------------------------------- #
def score_row(states: "OrderedDict[str, str]", *, record_id: str, score_run_id: str,
              shard_index: int, source_record_key: Optional[str] = None,
              evidence_ref: Optional[str] = None,
              evidence_sha256: Optional[str] = None,
              error_code: Optional[str] = None,
              error_ref: Optional[str] = None) -> dict[str, Any]:
    source_key = record_id if source_record_key is None else source_record_key
    if not record_id or not source_key:
        raise ValueError("record_id and source_record_key must be non-empty")
    masks = _masks_from_states(states)
    bucket = {b: 0 for b in "SHARE"}
    for sid, state in states.items():
        if state == "present":
            bucket[sid[0]] += 4
    total = sum(bucket.values())
    status_code = terminal_status_code(masks)
    status_name = _STATUS_NAME[status_code]
    digest = build_score_digest(
        score_run_id=score_run_id, shard_index=shard_index, record_id=record_id,
        source_record_key=source_key, status=status_name, total_score=total,
        bucket_scores=bucket, supported_mask=masks["supported_mask"],
        evaluable_mask=masks["evaluable_mask"], passed_mask=masks["passed_mask"],
        source_missing_mask=masks["source_missing_mask"],
        failed_mask=masks["failed_mask"], evidence_sha256=evidence_sha256,
        error_code=error_code,
    )
    return {
        "score_run_id": score_run_id, "record_id": record_id, "shard_index": shard_index,
        "source_record_key": source_key, "status": status_code, "total_score": total,
        "stewardship_score": bucket["S"], "harmonization_score": bucket["H"],
        "access_score": bucket["A"], "reusability_score": bucket["R"],
        "engagement_score": bucket["E"], "supported_mask": masks["supported_mask"],
        "evaluable_mask": masks["evaluable_mask"], "passed_mask": masks["passed_mask"],
        "source_missing_mask": masks["source_missing_mask"], "failed_mask": masks["failed_mask"],
        "evidence_ref": evidence_ref, "evidence_sha256": evidence_sha256,
        "score_digest": digest,
        "error_code": error_code, "error_ref": error_ref,
    }


def score_unsupported_record(
    *,
    record_id: str,
    source_record_key: str,
    score_run_id: str,
    shard_index: int,
    reason: str,
) -> dict[str, Any]:
    """Emit an evidenced release-universe row that cannot be scored.

    A production ID whose exact native key is absent from the corresponding
    frozen rich harvest is a tombstone, not a failed or not-evaluable scoring
    attempt. Repositories with no approved rich policy use the same terminal
    representation. The reason remains in the source audit; the compact CSV
    representation is deliberately all-unsupported with zero signal masks.
    """

    if reason not in UNSUPPORTED_RECORD_REASONS:
        raise ValueError(f"unknown unsupported-record reason: {reason}")
    row = score_row(
        _blank_states(),
        record_id=record_id,
        source_record_key=source_record_key,
        score_run_id=score_run_id,
        shard_index=shard_index,
    )
    if row["status"] != STATUS_CODES["unsupported"]:
        raise AssertionError("unsupported record did not produce status=unsupported")
    return row


def _csv_line(values) -> bytes:
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL).writerow(
        ["" if v is None else v for v in values])
    return buf.getvalue().encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_repo(*, repo: str, snapshot_path: str, table: str, scorer: RepoScorer,
             out_dir: Path, score_run_id: str, shard_count: int,
             batch_size: int = 100_000,
             identity_join: Optional[Mapping[str, Any]] = None,
             expected_input_records: Optional[int] = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    width = max(5, len(str(shard_count - 1)))
    shard_paths = [out_dir / f"{repo}-shard-{i:0{width}d}-of-{shard_count:0{width}d}.csv"
                   for i in range(shard_count)]
    streams = [p.with_name(p.name + ".partial").open("wb") for p in shard_paths]
    for s in streams:
        s.write(_csv_line(CSV_FIELDS))
    evidence_paths = [
        p.with_suffix(".evidence.jsonl") for p in shard_paths
    ] if scorer.emit_evidence else []
    evidence_streams = [
        p.with_name(p.name + ".partial").open("wb") for p in evidence_paths
    ]

    counts = {"input_records": 0, "terminal_rows": 0, "scored": 0, "unsupported": 0,
              "not_evaluable": 0, "failed": 0, "source_missing_records": 0,
              "dead_letter_rows": 0}
    per_shard_rows = [0] * shard_count
    per_shard_evidence_rows = [0] * shard_count
    dead = out_dir / f"{repo}.dead-letter.jsonl"
    dead_stream = dead.open("wb")

    con = duckdb.connect(snapshot_path, read_only=True)
    source_cols = [scorer.id_col] + [c for c in scorer.columns if c != scorer.id_col]
    if identity_join:
        required = {
            "xwalk_path",
            "repository_label",
            "source_join_column",
            "xwalk_join_column",
            "xwalk_source_key_column",
        }
        identity_fields = set(identity_join)
        if identity_fields not in (required, required | {"sidecar"}):
            raise ValueError(
                f"{repo}: identity_join requires {sorted(required)} and optional sidecar"
            )
        identifiers = [
            table,
            identity_join["source_join_column"],
            identity_join["xwalk_join_column"],
            identity_join["xwalk_source_key_column"],
            *source_cols,
        ]
        sidecar = identity_join.get("sidecar")
        if sidecar:
            sidecar_required = {
                "path",
                "table",
                "source_join_column",
                "sidecar_join_column",
                "value_column",
                "output_column",
            }
            if set(sidecar) != sidecar_required:
                raise ValueError(
                    f"{repo}: identity_join.sidecar fields must be {sorted(sidecar_required)}"
                )
            identifiers.extend(
                sidecar[key]
                for key in (
                    "table",
                    "source_join_column",
                    "sidecar_join_column",
                    "value_column",
                    "output_column",
                )
            )
        if not all(
            isinstance(value, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
            for value in identifiers
        ):
            raise ValueError(f"{repo}: identity_join contains an unsafe identifier")
        xwalk_path = str(identity_join["xwalk_path"]).replace("'", "''")
        con.execute(f"ATTACH '{xwalk_path}' AS xwalk_db (READ_ONLY)")
        source_join = identity_join["source_join_column"]
        xwalk_join = identity_join["xwalk_join_column"]
        source_key = identity_join["xwalk_source_key_column"]
        sidecar_join = ""
        if sidecar:
            sidecar_path = str(sidecar["path"]).replace("'", "''")
            con.execute(f"ATTACH '{sidecar_path}' AS sidecar_db (READ_ONLY)")
            sidecar_join = f'''
              LEFT JOIN (
                SELECT
                  "{sidecar['sidecar_join_column']}" AS join_key,
                  to_json(list("{sidecar['value_column']}" ORDER BY "{sidecar['value_column']}")) AS sidecar_value
                FROM sidecar_db."{sidecar['table']}"
                GROUP BY 1
              ) AS f
                ON lower(regexp_replace(CAST(s."{sidecar['source_join_column']}" AS VARCHAR), '^doi:', '')) =
                   lower(regexp_replace(CAST(f.join_key AS VARCHAR), '^doi:', ''))
            '''
        projection = ", ".join(
            (
                f'f.sidecar_value AS "{column}"'
                if sidecar and column == sidecar["output_column"]
                else f's."{column}"'
            )
            for column in source_cols
        )
        query = f'''
          SELECT
            x.record_id AS __production_record_id,
            COALESCE(NULLIF(x."{source_key}", ''), x.record_id) AS __source_record_key,
            {projection}
          FROM (
            SELECT * FROM xwalk_db.crosswalk WHERE repository = ?
          ) AS x
          LEFT JOIN "{table}" AS s
            ON lower(regexp_replace(CAST(s."{source_join}" AS VARCHAR), '^doi:', '')) =
               lower(regexp_replace(CAST(x."{xwalk_join}" AS VARCHAR), '^doi:', ''))
          {sidecar_join}
        '''
        select_cols = ["__production_record_id", "__source_record_key", *source_cols]
        cur = con.execute(query, [identity_join["repository_label"]])
    else:
        select_cols = source_cols
        quoted = ", ".join(f'"{c}"' for c in select_cols)
        cur = con.execute(f'SELECT {quoted} FROM "{table}"')
    try:
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            for values in rows:
                counts["input_records"] += 1
                row = dict(zip(select_cols, values))
                rid = row.get("__production_record_id", row.get(scorer.id_col))
                rid = None if rid is None else str(rid).strip()
                source_record_key = row.get("__source_record_key", rid)
                source_record_key = (
                    rid if source_record_key is None else str(source_record_key).strip()
                )
                if not rid:
                    counts["dead_letter_rows"] += 1
                    dead_stream.write((json.dumps(
                        {"ordinal": counts["input_records"] - 1,
                         "error_code": "missing_record_id",
                         "id_col": scorer.id_col}, separators=(",", ":")) + "\n").encode("utf-8"))
                    continue
                shard = shard_index_for_id(rid, shard_count)
                error_code = None
                try:
                    if identity_join and row.get(scorer.id_col) is None:
                        built = OrderedDict(
                            (
                                sid,
                                RuleDecision(
                                    "source_missing"
                                    if sid in scorer.supported_signals
                                    else "unsupported"
                                ),
                            )
                            for sid in SIGNAL_IDS
                        )
                    else:
                        built = scorer.builder(row)
                except Exception as exc:  # one malformed record must not abort 76M rows
                    if not scorer.emit_evidence:
                        raise
                    error_code = "rule_evaluation_failed"
                    built = OrderedDict(
                        (
                            sid,
                            RuleDecision(
                                "failed" if sid in scorer.supported_signals else "unsupported"
                            ),
                        )
                        for sid in SIGNAL_IDS
                    )
                decisions: Optional["OrderedDict[str, RuleDecision]"] = None
                if built and all(isinstance(value, RuleDecision) for value in built.values()):
                    decisions = OrderedDict((sid, built[sid]) for sid in SIGNAL_IDS)
                    states = OrderedDict(
                        (sid, decision.state) for sid, decision in decisions.items()
                    )
                else:
                    if scorer.emit_evidence:
                        raise RuntimeError(
                            f"{repo}: policy {scorer.policy_version} must return RuleDecision values"
                        )
                    states = OrderedDict((sid, str(built[sid])) for sid in SIGNAL_IDS)

                evidence_ref = None
                evidence_sha256 = None
                if decisions is not None and any(
                    decision.evidence for decision in decisions.values()
                ):
                    _, evidence_payload, evidence_sha256 = build_evidence_bundle(
                        rid, decisions
                    )
                    evidence_streams[shard].write(evidence_payload + b"\n")
                    per_shard_evidence_rows[shard] += 1
                    evidence_ref = (
                        f"{evidence_paths[shard].name}#sha256={evidence_sha256}"
                    )
                srow = score_row(states, record_id=rid, score_run_id=score_run_id,
                                 shard_index=shard,
                                 source_record_key=source_record_key,
                                 evidence_ref=evidence_ref,
                                 evidence_sha256=evidence_sha256,
                                 error_code=error_code)
                streams[shard].write(_csv_line([srow[f] for f in CSV_FIELDS]))
                per_shard_rows[shard] += 1
                counts["terminal_rows"] += 1
                counts[_STATUS_NAME[srow["status"]]] += 1
                if srow["source_missing_mask"]:
                    counts["source_missing_records"] += 1
    finally:
        con.close()
        for s in streams:
            s.flush(); os.fsync(s.fileno()); s.close()
        for s in evidence_streams:
            s.flush(); os.fsync(s.fileno()); s.close()
        dead_stream.flush(); os.fsync(dead_stream.fileno()); dead_stream.close()

    coverage = counts["scored"] + counts["unsupported"] + counts["not_evaluable"] + counts["failed"]
    if coverage != counts["terminal_rows"]:
        raise RuntimeError(f"{repo}: coverage {coverage} != terminal_rows {counts['terminal_rows']}")
    if counts["terminal_rows"] + counts["dead_letter_rows"] != counts["input_records"]:
        raise RuntimeError(f"{repo}: terminal+dead != input")
    if expected_input_records is not None and counts["input_records"] != expected_input_records:
        raise RuntimeError(
            f"{repo}: input_records {counts['input_records']} != expected {expected_input_records}"
        )

    shards_meta = []
    for i, p in enumerate(shard_paths):
        partial = p.with_name(p.name + ".partial")
        os.replace(partial, p)
        shards_meta.append({
            "shard_index": i, "uri": p.name, "row_count": per_shard_rows[i],
            "sha256": _sha256_file(p), "byte_count": p.stat().st_size,
        })

    evidence_meta = []
    for i, p in enumerate(evidence_paths):
        partial = p.with_name(p.name + ".partial")
        os.replace(partial, p)
        evidence_meta.append({
            "shard_index": i,
            "uri": p.name,
            "row_count": per_shard_evidence_rows[i],
            "sha256": _sha256_file(p),
            "byte_count": p.stat().st_size,
        })

    snapshot_meta = {
        "path": snapshot_path,
        "table": table,
        "kind": scorer.kind,
        "supported_columns": scorer.columns,
        "id_col": scorer.id_col,
    }
    if identity_join:
        snapshot_meta["identity_join"] = dict(identity_join)
    if scorer.emit_evidence:
        snapshot_meta["policy_version"] = scorer.policy_version

    manifest = {
        "manifest_contract": {
            "name": "tier1-record-scores-manifest",
            "version": "2.0.0" if scorer.emit_evidence else "1.0.0",
        },
        "repo": repo, "score_run_id": score_run_id,
        "rubric_version": scorer.rubric_version,
        "artifact_format": "record-scores-csv-v1",
        "partition_algorithm": SHARD_ALGORITHM, "shard_count": shard_count,
        "csv_header": list(CSV_FIELDS),
        "encoding": "UTF-8", "csv_dialect": "RFC4180 with LF record separators",
        "snapshot": snapshot_meta,
        "counts": counts,
        "reconciliation": {
            "coverage_equation": "input_records = scored + unsupported + not_evaluable + failed + dead_letter",
            "coverage_total": coverage, "valid": True,
        },
        "shards": shards_meta,
        "dead_letter": {"uri": dead.name, "row_count": counts["dead_letter_rows"],
                        "sha256": _sha256_file(dead), "byte_count": dead.stat().st_size},
    }
    if scorer.emit_evidence:
        manifest["evidence"] = {
            "contract": {
                "name": EVIDENCE_CONTRACT_NAME,
                "version": EVIDENCE_CONTRACT_VERSION,
                "schema_sha256": EVIDENCE_SCHEMA_FILE_SHA256,
            },
            "interpretability_map_version": MAP_VERSION,
            "row_count": sum(per_shard_evidence_rows),
            "sidecars": evidence_meta,
        }
        manifest["identity"] = {
            "rubric_file_sha256": RUBRIC_FILE_SHA256,
            "rubric_semantic_sha256": RUBRIC_SEMANTIC_SHA256,
            "interpretability_map_file_sha256": MAP_FILE_SHA256,
            "interpretability_map_semantic_sha256": MAP_SEMANTIC_SHA256,
            "policy_sha256": scorer.policy_sha256,
        }
    mpath = out_dir / f"{repo}.record-scores-manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _table_columns(snapshot_path: str, table: str) -> frozenset:
    con = duckdb.connect(snapshot_path, read_only=True)
    try:
        return frozenset(r[1] for r in con.execute(f'PRAGMA table_info("{table}")').fetchall())
    finally:
        con.close()


def scorer_for(repo: str, captured: list[str], id_col: str, *,
               snapshot_path: str = "", table: str = "share_evidence",
               rubric_version: str = EXPECTED_RUBRIC_VERSION,
               policy_version: str = "1.0.0") -> RepoScorer:
    if rubric_version == "2.0.0-beta.2" or policy_version == "2.0.0":
        from .tier1_score_compat import compatibility_scorer, profile_for

        return compatibility_scorer(profile_for(repo))
    if repo == "openaire":
        return OPENAIRE_SCORER
    if repo == "zenodo":
        return ZENODO_SCORER
    if repo == "edi":
        return edi_scorer(captured, _table_columns(snapshot_path, table))
    return canonical_scorer(id_col, captured)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Emit Tier-1 record-scores-csv-v1 shards for one repo.")
    p.add_argument("--registry", type=Path, required=True, help="registry/<repo>.source.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--score-run-id", required=True)
    p.add_argument("--shard-count", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=100_000)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    receipt = json.loads(args.registry.read_text(encoding="utf-8"))
    repo = receipt["repo"]
    scorer = scorer_for(repo, receipt.get("captured_signals", []),
                        receipt.get("id_col", "record_id"),
                        snapshot_path=receipt["snapshot_path"],
                        table=receipt.get("table", "share_evidence"),
                        rubric_version=receipt.get(
                            "rubric_version", EXPECTED_RUBRIC_VERSION
                        ),
                        policy_version=receipt.get("policy_version", "1.0.0"))
    manifest = run_repo(
        repo=repo, snapshot_path=receipt["snapshot_path"],
        table=receipt.get("table", "share_evidence"), scorer=scorer,
        out_dir=args.out_dir, score_run_id=args.score_run_id,
        shard_count=args.shard_count, batch_size=args.batch_size,
        identity_join=receipt.get("identity_join"),
        expected_input_records=receipt.get("eligible_record_count"),
    )
    print(json.dumps({"repo": repo, "counts": manifest["counts"],
                      "shards": len(manifest["shards"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
