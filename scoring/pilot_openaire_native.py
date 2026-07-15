"""Cost-guarded aggregate pilot for OpenAIRE native evidence.

The CLI intentionally exposes no full-export mode. It validates a caller-owned
frozen-ID table and executes only the aggregate coverage query needed to decide
whether a later full extraction is safe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .openaire_native import (
    EXPECTED_FROZEN_IDS,
    NATIVE_ADAPTER_NAME,
    NATIVE_ADAPTER_SHA256,
    NATIVE_ADAPTER_VERSION,
    NATIVE_CONTRACT_NAME,
    NATIVE_CONTRACT_SHA256,
    NATIVE_CONTRACT_VERSION,
    SOURCE_LOCATION,
    SOURCE_TABLE,
    load_native_contract,
    native_query_parameters,
    normalize_evaluation_time,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_ROOT = Path(__file__).resolve().parent / "sql"
VALIDATE_SQL_PATH = SQL_ROOT / "openaire_native_validate.sql"
COVERAGE_SQL_PATH = SQL_ROOT / "openaire_native_coverage.sql"
EXTRACT_SQL_PATH = SQL_ROOT / "openaire_native_extract.sql"
UNMATCHED_NAMESPACES_SQL_PATH = (
    SQL_ROOT / "openaire_native_unmatched_namespaces.sql"
)
CHECKPOINT_VERSION = "1.0.0"
RUN_RECEIPT_VERSION = "1.0.0"
HARD_COST_CAP_USD = Decimal("2.00")
DEFAULT_PRICE_USD_PER_TIB = Decimal("6.25")
DEFAULT_MAX_BYTES_BILLED = 200_000_000_000
BYTES_PER_TIB = 1 << 40
_TABLE_ID = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}\."
    r"[A-Za-z_][A-Za-z0-9_]{0,1023}\."
    r"[A-Za-z_][A-Za-z0-9_$-]{0,1023}$"
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


class OpenAIRENativePilotError(RuntimeError):
    """The pilot cannot proceed without violating its source or cost contract."""


class OpenAIRENativeBudgetError(OpenAIRENativePilotError):
    """A dry run or requested billing ceiling exceeds the hard cost cap."""


class OpenAIRENativeCheckpointError(OpenAIRENativePilotError):
    """A checkpoint belongs to different immutable pilot inputs."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def bytes_to_usd(byte_count: int, price_usd_per_tib: Decimal) -> Decimal:
    if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count < 0:
        raise OpenAIRENativeBudgetError("byte count must be a non-negative integer")
    return Decimal(byte_count) * price_usd_per_tib / Decimal(BYTES_PER_TIB)


def max_bytes_for_cost(cost_usd: Decimal, price_usd_per_tib: Decimal) -> int:
    if cost_usd <= 0 or price_usd_per_tib <= 0:
        raise OpenAIRENativeBudgetError("cost and price must be positive")
    return int(
        (
            cost_usd * Decimal(BYTES_PER_TIB) / price_usd_per_tib
        ).to_integral_value(rounding=ROUND_FLOOR)
    )


def _validate_table_id(value: str, label: str) -> str:
    if not isinstance(value, str) or _TABLE_ID.fullmatch(value) is None:
        raise OpenAIRENativePilotError(
            f"{label} must be a project.dataset.table BigQuery identifier"
        )
    return value


def render_query(path: Path, *, source_table: str, frozen_table: str) -> str:
    source = _validate_table_id(source_table, "source_table")
    frozen = _validate_table_id(frozen_table, "frozen_table")
    try:
        template = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OpenAIRENativePilotError(f"cannot read SQL template {path}: {exc}") from exc
    if template.count("{{SOURCE_TABLE}}") != 1:
        raise OpenAIRENativePilotError(
            f"SQL template {path.name} must contain SOURCE_TABLE exactly once"
        )
    if template.count("{{FROZEN_TABLE}}") != 1:
        raise OpenAIRENativePilotError(
            f"SQL template {path.name} must contain FROZEN_TABLE exactly once"
        )
    rendered = template.replace("{{SOURCE_TABLE}}", source).replace(
        "{{FROZEN_TABLE}}", frozen
    )
    if "{{" in rendered or "}}" in rendered:
        raise OpenAIRENativePilotError(
            f"SQL template {path.name} contains an unresolved placeholder"
        )
    return rendered


@dataclass(frozen=True)
class QuerySpec:
    name: str
    sql: str
    parameters: Mapping[str, Any]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class QueryResult:
    job_id: str
    total_bytes_processed: int
    total_bytes_billed: int
    rows: tuple[Mapping[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "total_bytes_processed": self.total_bytes_processed,
            "total_bytes_billed": self.total_bytes_billed,
            "rows": [dict(row) for row in self.rows],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "QueryResult":
        return cls(
            job_id=str(value["job_id"]),
            total_bytes_processed=int(value["total_bytes_processed"]),
            total_bytes_billed=int(value["total_bytes_billed"]),
            rows=tuple(dict(row) for row in value.get("rows", [])),
        )


class QueryBackend(Protocol):
    def dry_run(
        self, spec: QuerySpec, *, maximum_bytes_billed: int, job_id: str
    ) -> QueryResult: ...

    def execute(
        self, spec: QuerySpec, *, maximum_bytes_billed: int, job_id: str
    ) -> QueryResult: ...


def _is_transient_google_error(exc: BaseException) -> bool:
    try:
        from google.api_core import exceptions as google_exceptions
    except ImportError:
        return False
    transient = (
        google_exceptions.DeadlineExceeded,
        google_exceptions.GatewayTimeout,
        google_exceptions.InternalServerError,
        google_exceptions.ServiceUnavailable,
        google_exceptions.TooManyRequests,
    )
    return isinstance(exc, transient)


class GoogleBigQueryBackend:
    """BigQuery client with deterministic job IDs and transient-only retries."""

    def __init__(self, *, billing_project: str, location: str = SOURCE_LOCATION):
        try:
            from google.cloud import bigquery
        except ImportError as exc:
            raise OpenAIRENativePilotError(
                "google-cloud-bigquery is required; install requirements-openaire-native.txt"
            ) from exc
        self._bigquery = bigquery
        self._client = bigquery.Client(project=billing_project, location=location)
        self._location = location

    def _query_parameters(self, values: Mapping[str, Any]) -> list[Any]:
        parameters = []
        for name in sorted(values):
            value = values[name]
            if isinstance(value, list):
                parameters.append(
                    self._bigquery.ArrayQueryParameter(name, "STRING", value)
                )
            elif isinstance(value, str):
                parameters.append(
                    self._bigquery.ScalarQueryParameter(name, "STRING", value)
                )
            else:
                raise OpenAIRENativePilotError(
                    f"query parameter {name} has unsupported type {type(value).__name__}"
                )
        return parameters

    def _job_config(
        self,
        spec: QuerySpec,
        *,
        dry_run: bool,
        maximum_bytes_billed: int,
    ) -> Any:
        return self._bigquery.QueryJobConfig(
            dry_run=dry_run,
            use_query_cache=False,
            maximum_bytes_billed=maximum_bytes_billed,
            query_parameters=self._query_parameters(spec.parameters),
            labels={
                "component": "sharescore-native",
                "query": spec.name.replace("_", "-")[:63],
            },
        )

    @retry(
        retry=retry_if_exception(_is_transient_google_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        reraise=True,
        before_sleep=lambda state: LOGGER.warning(
            "retrying transient BigQuery operation attempt=%s error=%s",
            state.attempt_number,
            state.outcome.exception() if state.outcome else "unknown",
        ),
    )
    def _submit_or_get(self, spec: QuerySpec, *, config: Any, job_id: str) -> Any:
        try:
            return self._client.query(
                spec.sql,
                job_config=config,
                job_id=job_id,
                job_retry=None,
                location=self._location,
            )
        except Exception as exc:
            try:
                from google.api_core.exceptions import Conflict
            except ImportError:
                Conflict = ()  # type: ignore[assignment]
            if Conflict and isinstance(exc, Conflict):
                return self._client.get_job(job_id, location=self._location)
            raise

    def dry_run(
        self, spec: QuerySpec, *, maximum_bytes_billed: int, job_id: str
    ) -> QueryResult:
        config = self._job_config(
            spec, dry_run=True, maximum_bytes_billed=maximum_bytes_billed
        )
        job = self._submit_or_get(spec, config=config, job_id=job_id)
        return QueryResult(
            job_id=job.job_id or job_id,
            total_bytes_processed=int(job.total_bytes_processed or 0),
            total_bytes_billed=int(job.total_bytes_billed or 0),
        )

    def execute(
        self, spec: QuerySpec, *, maximum_bytes_billed: int, job_id: str
    ) -> QueryResult:
        config = self._job_config(
            spec, dry_run=False, maximum_bytes_billed=maximum_bytes_billed
        )
        job = self._submit_or_get(spec, config=config, job_id=job_id)
        rows = tuple(dict(row.items()) for row in job.result())
        return QueryResult(
            job_id=job.job_id or job_id,
            total_bytes_processed=int(job.total_bytes_processed or 0),
            total_bytes_billed=int(job.total_bytes_billed or 0),
            rows=rows,
        )


@dataclass(frozen=True)
class PilotConfig:
    billing_project: str
    frozen_table: str
    frozen_manifest_sha256: str
    run_id: str
    evaluation_time: str
    output_dir: Path
    source_table: str = SOURCE_TABLE
    location: str = SOURCE_LOCATION
    expected_frozen_ids: int = EXPECTED_FROZEN_IDS
    maximum_bytes_billed: int = DEFAULT_MAX_BYTES_BILLED
    max_cost_usd: Decimal = HARD_COST_CAP_USD
    price_usd_per_tib: Decimal = DEFAULT_PRICE_USD_PER_TIB

    def validate(self) -> "PilotConfig":
        _validate_table_id(self.source_table, "source_table")
        _validate_table_id(self.frozen_table, "frozen_table")
        if not isinstance(self.billing_project, str) or not self.billing_project.strip():
            raise OpenAIRENativePilotError("billing_project must be non-empty")
        if _SHA256.fullmatch(self.frozen_manifest_sha256) is None:
            raise OpenAIRENativePilotError(
                "frozen_manifest_sha256 must be a lowercase SHA-256 digest"
            )
        if _RUN_ID.fullmatch(self.run_id) is None:
            raise OpenAIRENativePilotError(
                "run_id must contain lowercase letters, digits, underscores, or hyphens"
            )
        try:
            normalized_evaluation_time = normalize_evaluation_time(
                self.evaluation_time
            )
        except (TypeError, ValueError) as exc:
            raise OpenAIRENativePilotError(
                "evaluation_time must be an explicit timezone-aware ISO-8601 timestamp"
            ) from exc
        if self.evaluation_time != normalized_evaluation_time:
            raise OpenAIRENativePilotError(
                "evaluation_time must use canonical UTC form ending in Z"
            )
        if self.location != SOURCE_LOCATION:
            raise OpenAIRENativePilotError(
                f"location must be {SOURCE_LOCATION} for the pinned source"
            )
        if self.expected_frozen_ids != EXPECTED_FROZEN_IDS:
            raise OpenAIRENativePilotError("expected frozen ID count cannot be overridden")
        if self.max_cost_usd <= 0 or self.max_cost_usd > HARD_COST_CAP_USD:
            raise OpenAIRENativeBudgetError(
                f"max_cost_usd must be positive and no more than {HARD_COST_CAP_USD}"
            )
        maximum_by_cost = max_bytes_for_cost(
            self.max_cost_usd, self.price_usd_per_tib
        )
        if (
            not isinstance(self.maximum_bytes_billed, int)
            or isinstance(self.maximum_bytes_billed, bool)
            or self.maximum_bytes_billed <= 0
            or self.maximum_bytes_billed > maximum_by_cost
        ):
            raise OpenAIRENativeBudgetError(
                "maximum_bytes_billed exceeds the configured hard run-cost cap"
            )
        self.output_dir.resolve()
        return self


@dataclass
class Checkpoint:
    path: Path
    identity: Mapping[str, Any]
    stages: dict[str, Any] = field(default_factory=dict)

    @property
    def identity_sha256(self) -> str:
        return _sha256_value(self.identity)

    @classmethod
    def open(
        cls,
        *,
        path: Path,
        identity: Mapping[str, Any],
        resume: bool,
    ) -> "Checkpoint":
        checkpoint = cls(path=path, identity=dict(identity))
        if not path.exists():
            if resume:
                raise OpenAIRENativeCheckpointError(
                    f"resume requested but checkpoint does not exist: {path}"
                )
            return checkpoint
        if not resume:
            raise OpenAIRENativeCheckpointError(
                f"checkpoint already exists; use --resume or a new run ID: {path}"
            )
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OpenAIRENativeCheckpointError(
                f"cannot load checkpoint {path}: {exc}"
            ) from exc
        if document.get("version") != CHECKPOINT_VERSION:
            raise OpenAIRENativeCheckpointError("checkpoint version moved")
        if document.get("identity_sha256") != checkpoint.identity_sha256:
            raise OpenAIRENativeCheckpointError(
                "checkpoint immutable input fingerprint does not match"
            )
        if document.get("identity") != dict(identity):
            raise OpenAIRENativeCheckpointError(
                "checkpoint immutable inputs do not match"
            )
        stages = document.get("stages")
        if not isinstance(stages, dict):
            raise OpenAIRENativeCheckpointError("checkpoint stages must be an object")
        checkpoint.stages = stages
        return checkpoint

    def save(self) -> None:
        document = {
            "version": CHECKPOINT_VERSION,
            "identity": dict(self.identity),
            "identity_sha256": self.identity_sha256,
            "stages": self.stages,
        }
        _atomic_json_write(self.path, document)

    def query_result(self, stage: str) -> Optional[QueryResult]:
        value = self.stages.get(stage)
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise OpenAIRENativeCheckpointError(
                f"checkpoint stage {stage} is malformed"
            )
        return QueryResult.from_dict(value)

    def record_query_result(self, stage: str, result: QueryResult) -> None:
        self.stages[stage] = result.as_dict()
        self.save()


def _atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        indent=2,
    ) + "\n"
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _append_dead_letter(path: Path, *, config: PilotConfig, exc: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "contract": NATIVE_CONTRACT_NAME,
        "contract_sha256": NATIVE_CONTRACT_SHA256,
        "run_id": config.run_id,
        "evaluation_time": config.evaluation_time,
        "frozen_manifest_sha256": config.frozen_manifest_sha256,
        "error_type": type(exc).__name__,
        "error": str(exc)[:2000],
    }
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(_canonical_bytes(entry).decode("utf-8") + "\n")


def _one_row(result: QueryResult, query_name: str) -> dict[str, Any]:
    if len(result.rows) != 1:
        raise OpenAIRENativePilotError(
            f"{query_name} must return exactly one row, got {len(result.rows)}"
        )
    return {key: int(value) for key, value in result.rows[0].items()}


def _validate_frozen_and_source(row: Mapping[str, int], expected: int) -> None:
    required = {
        "frozen_row_count",
        "frozen_distinct_id_count",
        "frozen_invalid_id_count",
        "frozen_non_ascii_id_count",
        "native_row_count",
        "native_distinct_id_count",
        "native_invalid_id_count",
    }
    missing = sorted(required - set(row))
    if missing:
        raise OpenAIRENativePilotError(
            "validation query omitted field(s): " + ", ".join(missing)
        )
    failures = []
    if row["frozen_row_count"] != expected:
        failures.append(
            f"frozen row count {row['frozen_row_count']:,} != {expected:,}"
        )
    if row["frozen_distinct_id_count"] != expected:
        failures.append(
            "frozen IDs are not exactly unique at the expected population count"
        )
    if row["frozen_invalid_id_count"] != 0:
        failures.append("frozen IDs contain null or blank values")
    if row["frozen_non_ascii_id_count"] != 0:
        failures.append("frozen IDs contain non-ASCII values")
    if row["native_row_count"] != row["native_distinct_id_count"]:
        failures.append("native source IDs are not unique")
    if row["native_invalid_id_count"] != 0:
        failures.append("native source IDs contain null or blank values")
    if failures:
        raise OpenAIRENativePilotError("; ".join(failures))


def _coverage_issues(row: Mapping[str, int], expected: int) -> list[str]:
    required = {
        "joined_row_count",
        "matched_native_count",
        "unmatched_frozen_count",
        "malformed_best_access_count",
        "malformed_instances_count",
        "malformed_descriptions_count",
        "malformed_subjects_count",
        "malformed_authors_count",
    }
    missing = sorted(required - set(row))
    if missing:
        return ["coverage query omitted field(s): " + ", ".join(missing)]
    issues = []
    if row["joined_row_count"] != expected:
        issues.append(
            f"joined row count {row['joined_row_count']:,} != frozen {expected:,}"
        )
    if row["matched_native_count"] + row["unmatched_frozen_count"] != expected:
        issues.append("matched plus unmatched counts do not reconcile")
    if row["unmatched_frozen_count"] != 0:
        issues.append(
            f"{row['unmatched_frozen_count']:,} frozen IDs have no exact native match"
        )
    malformed_fields = (
        "malformed_best_access_count",
        "malformed_instances_count",
        "malformed_descriptions_count",
        "malformed_subjects_count",
        "malformed_authors_count",
    )
    malformed_total = sum(row[field] for field in malformed_fields)
    if malformed_total:
        issues.append(f"{malformed_total:,} malformed native JSON field observations")
    return issues


def _query_specs(config: PilotConfig) -> tuple[QuerySpec, QuerySpec]:
    validation = QuerySpec(
        name="validate",
        sql=render_query(
            VALIDATE_SQL_PATH,
            source_table=config.source_table,
            frozen_table=config.frozen_table,
        ),
        parameters={},
    )
    coverage = QuerySpec(
        name="coverage",
        sql=render_query(
            COVERAGE_SQL_PATH,
            source_table=config.source_table,
            frozen_table=config.frozen_table,
        ),
        parameters=native_query_parameters(),
    )
    return validation, coverage


def _job_id(config: PilotConfig, operation: str, spec: QuerySpec) -> str:
    suffix = hashlib.sha256(
        f"{config.run_id}:{operation}:{spec.sha256}".encode("utf-8")
    ).hexdigest()[:16]
    return f"sharescore_native_{config.run_id}_{operation}_{suffix}"[:1024]


def run_coverage_pilot(
    config: PilotConfig,
    *,
    backend: QueryBackend,
    resume: bool = False,
    dry_run_only: bool = False,
) -> dict[str, Any]:
    config.validate()
    contract = load_native_contract()
    validation_spec, coverage_spec = _query_specs(config)
    identity = {
        "run_id": config.run_id,
        "contract_sha256": NATIVE_CONTRACT_SHA256,
        "adapter_sha256": NATIVE_ADAPTER_SHA256,
        "source_table": config.source_table,
        "frozen_table": config.frozen_table,
        "frozen_manifest_sha256": config.frozen_manifest_sha256,
        "expected_frozen_ids": config.expected_frozen_ids,
        "evaluation_time": config.evaluation_time,
        "location": config.location,
        "maximum_bytes_billed": config.maximum_bytes_billed,
        "max_cost_usd": f"{config.max_cost_usd:.2f}",
        "price_usd_per_tib": f"{config.price_usd_per_tib:.2f}",
        "validation_query_sha256": validation_spec.sha256,
        "coverage_query_sha256": coverage_spec.sha256,
    }
    checkpoint = Checkpoint.open(
        path=config.output_dir / f"{config.run_id}.checkpoint.json",
        identity=identity,
        resume=resume,
    )
    dead_letter_path = config.output_dir / f"{config.run_id}.dead-letters.jsonl"
    try:
        dry_results: dict[str, QueryResult] = {}
        for spec in (validation_spec, coverage_spec):
            stage = f"dry_run_{spec.name}"
            result = checkpoint.query_result(stage)
            if result is None:
                result = backend.dry_run(
                    spec,
                    maximum_bytes_billed=config.maximum_bytes_billed,
                    job_id=_job_id(config, "dry", spec),
                )
                checkpoint.record_query_result(stage, result)
            dry_results[spec.name] = result

        projected_bytes = sum(
            result.total_bytes_processed for result in dry_results.values()
        )
        projected_cost = bytes_to_usd(projected_bytes, config.price_usd_per_tib)
        if projected_cost > config.max_cost_usd:
            raise OpenAIRENativeBudgetError(
                "aggregate dry-run estimate "
                f"${projected_cost:.6f} exceeds ${config.max_cost_usd:.2f} cap"
            )

        base_receipt: dict[str, Any] = {
            "receipt": {
                "name": "sharescore-openaire-native-coverage-pilot",
                "version": RUN_RECEIPT_VERSION,
            },
            "contract": {
                "name": NATIVE_CONTRACT_NAME,
                "version": NATIVE_CONTRACT_VERSION,
                "sha256": NATIVE_CONTRACT_SHA256,
            },
            "adapter": {
                "name": NATIVE_ADAPTER_NAME,
                "version": NATIVE_ADAPTER_VERSION,
                "sha256": NATIVE_ADAPTER_SHA256,
            },
            "run": {
                "run_id": config.run_id,
                "evaluation_time": config.evaluation_time,
                "location": config.location,
                "billing_project": config.billing_project,
            },
            "source": {
                "table": config.source_table,
                "model_version": contract["contract"]["source_model_version"],
            },
            "frozen_eligibility": {
                "table": config.frozen_table,
                "manifest_sha256": config.frozen_manifest_sha256,
                "expected_unique_ids": config.expected_frozen_ids,
            },
            "queries": {
                spec.name: {
                    "sha256": spec.sha256,
                    "dry_run": dry_results[spec.name].as_dict(),
                }
                for spec in (validation_spec, coverage_spec)
            },
            "budget": {
                "projected_bytes_processed": projected_bytes,
                "projected_cost_usd": f"{projected_cost:.6f}",
                "maximum_bytes_billed_per_query": config.maximum_bytes_billed,
                "maximum_bytes_billed_for_run": max_bytes_for_cost(
                    config.max_cost_usd, config.price_usd_per_tib
                ),
                "price_usd_per_tib": f"{config.price_usd_per_tib:.2f}",
                "hard_cost_cap_usd": f"{config.max_cost_usd:.2f}",
            },
            "full_export_executed": False,
        }
        if dry_run_only:
            receipt = {
                **base_receipt,
                "status": "dry_run_only",
                "unsupported_signals": contract["unsupported_signals"],
            }
            receipt["receipt_sha256"] = _sha256_value(receipt)
            _atomic_json_write(
                config.output_dir / f"{config.run_id}.coverage-receipt.json",
                receipt,
            )
            return receipt

        run_byte_ceiling = max_bytes_for_cost(
            config.max_cost_usd, config.price_usd_per_tib
        )
        validation_ceiling = min(
            config.maximum_bytes_billed,
            run_byte_ceiling
            - dry_results[coverage_spec.name].total_bytes_processed,
        )
        if (
            validation_ceiling
            < dry_results[validation_spec.name].total_bytes_processed
        ):
            raise OpenAIRENativeBudgetError(
                "validation query cannot fit inside the cumulative run-cost cap"
            )
        validation_result = checkpoint.query_result("execute_validate")
        if validation_result is None:
            validation_result = backend.execute(
                validation_spec,
                maximum_bytes_billed=validation_ceiling,
                job_id=_job_id(config, "execute", validation_spec),
            )
            checkpoint.record_query_result("execute_validate", validation_result)
        if validation_result.total_bytes_billed > validation_ceiling:
            raise OpenAIRENativeBudgetError(
                "validation query exceeded its cumulative-budget allocation"
            )
        validation_row = _one_row(validation_result, "validation")
        _validate_frozen_and_source(validation_row, config.expected_frozen_ids)

        coverage_ceiling = min(
            config.maximum_bytes_billed,
            run_byte_ceiling - validation_result.total_bytes_billed,
        )
        if coverage_ceiling < dry_results[coverage_spec.name].total_bytes_processed:
            raise OpenAIRENativeBudgetError(
                "coverage query cannot fit inside the remaining run-cost cap"
            )
        coverage_result = checkpoint.query_result("execute_coverage")
        if coverage_result is None:
            coverage_result = backend.execute(
                coverage_spec,
                maximum_bytes_billed=coverage_ceiling,
                job_id=_job_id(config, "execute", coverage_spec),
            )
            checkpoint.record_query_result("execute_coverage", coverage_result)
        if coverage_result.total_bytes_billed > coverage_ceiling:
            raise OpenAIRENativeBudgetError(
                "coverage query exceeded its cumulative-budget allocation"
            )
        coverage_row = _one_row(coverage_result, "coverage")
        issues = _coverage_issues(coverage_row, config.expected_frozen_ids)
        total_billed = (
            validation_result.total_bytes_billed + coverage_result.total_bytes_billed
        )
        actual_cost = bytes_to_usd(total_billed, config.price_usd_per_tib)
        if actual_cost > config.max_cost_usd:
            raise OpenAIRENativeBudgetError(
                f"actual billed cost ${actual_cost:.6f} exceeded hard cap"
            )
        for spec, result in (
            (validation_spec, validation_result),
            (coverage_spec, coverage_result),
        ):
            base_receipt["queries"][spec.name]["execute"] = result.as_dict()
        base_receipt["budget"].update(
            {
                "execution_maximum_bytes_billed": {
                    "validate": validation_ceiling,
                    "coverage": coverage_ceiling,
                },
                "actual_bytes_billed": total_billed,
                "actual_cost_usd": f"{actual_cost:.6f}",
            }
        )
        receipt = {
            **base_receipt,
            "validation": validation_row,
            "coverage": coverage_row,
            "unsupported_signals": contract["unsupported_signals"],
            "issues": issues,
            "status": "passed" if not issues else "blocked",
        }
        receipt["receipt_sha256"] = _sha256_value(receipt)
        _atomic_json_write(
            config.output_dir / f"{config.run_id}.coverage-receipt.json",
            receipt,
        )
        checkpoint.stages["publish_receipt"] = {
            "receipt_sha256": receipt["receipt_sha256"],
            "status": receipt["status"],
        }
        checkpoint.save()
        return receipt
    except Exception as exc:
        _append_dead_letter(dead_letter_path, config=config, exc=exc)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an exact frozen OpenAIRE ID table and run aggregate-only "
            "native evidence coverage. Full export is intentionally unavailable."
        )
    )
    parser.add_argument("--billing-project", required=True)
    parser.add_argument("--frozen-table", required=True)
    parser.add_argument("--frozen-manifest-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--evaluation-time", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-table", default=SOURCE_TABLE)
    parser.add_argument("--location", default=SOURCE_LOCATION)
    parser.add_argument(
        "--maximum-bytes-billed", type=int, default=DEFAULT_MAX_BYTES_BILLED
    )
    parser.add_argument("--max-cost-usd", type=Decimal, default=HARD_COST_CAP_USD)
    parser.add_argument(
        "--price-usd-per-tib", type=Decimal, default=DEFAULT_PRICE_USD_PER_TIB
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run-only", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    config = PilotConfig(
        billing_project=args.billing_project,
        frozen_table=args.frozen_table,
        frozen_manifest_sha256=args.frozen_manifest_sha256,
        run_id=args.run_id,
        evaluation_time=args.evaluation_time,
        output_dir=args.output_dir,
        source_table=args.source_table,
        location=args.location,
        maximum_bytes_billed=args.maximum_bytes_billed,
        max_cost_usd=args.max_cost_usd,
        price_usd_per_tib=args.price_usd_per_tib,
    )
    try:
        backend = GoogleBigQueryBackend(
            billing_project=config.billing_project, location=config.location
        )
        receipt = run_coverage_pilot(
            config,
            backend=backend,
            resume=args.resume,
            dry_run_only=args.dry_run_only,
        )
    except OpenAIRENativePilotError as exc:
        LOGGER.error("%s", exc)
        return 2
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] in {"passed", "dry_run_only"} else 3


if __name__ == "__main__":
    sys.exit(main())
