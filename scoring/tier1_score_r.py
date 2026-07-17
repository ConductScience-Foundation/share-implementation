"""Portable SHARE 2.0 medium-broad R-bucket rules.

The rules in this module implement ``share2-interpretability-map-1.0.0`` for
R1--R5.  They deliberately depend only on evidence supplied by the caller;
there is no import from the ShareScore application or from another worktree.

``evaluate_r`` is the evidence-preserving API.  Each signal result contains a
versioned rule id, a terminal state, the first matching approved form, and all
deterministically ordered locators for that form.  ``score_r`` retains the old
``True``/``False``/``None`` projection for callers that only need decisions.

Observation semantics are explicit:

* ``None`` (or an explicitly incomplete source) -> ``source_missing``;
* an observed empty evidence surface -> ``absent``;
* an approved form observed even in a partial source -> ``present``.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import PurePosixPath
import re
from typing import Any, Iterable, Mapping, Optional


INTERPRETABILITY_MAP_VERSION = "1.0.0"
R_RULESET_VERSION = "1.0.0"


def _rule(signal_id: str, forms: tuple[str, ...]) -> dict[str, Any]:
    return {
        "rule_id": f"{signal_id}.medium-broad.v1",
        "mapping_version": INTERPRETABILITY_MAP_VERSION,
        "ruleset_version": R_RULESET_VERSION,
        "match": "anyOf",
        "forms": forms,
    }


# Form order is policy: when more than one approved form is present, the first
# one below is the canonical receipt.  All locators for that form are retained.
R_RULE_REGISTRY: "OrderedDict[str, dict[str, Any]]" = OrderedDict(
    (
        (
            "R1",
            _rule(
                "R1",
                (
                    "R1.readme",
                    "R1.documentation-file",
                    "R1.docs-folder",
                    "R1.data-dictionary",
                    "R1.codebook",
                    "R1.user-guide",
                    "R1.protocol-file",
                    "R1.project-wiki",
                ),
            ),
        ),
        (
            "R2",
            _rule(
                "R2",
                (
                    "R2.code-file",
                    "R2.code-folder",
                    "R2.linked-code-repository",
                ),
            ),
        ),
        (
            "R3",
            _rule(
                "R3",
                (
                    "R3.requirements-file",
                    "R3.environment-file",
                    "R3.container-file",
                    "R3.package-manifest",
                    "R3.python-project",
                    "R3.declared-manifest",
                ),
            ),
        ),
        (
            "R4",
            _rule(
                "R4",
                (
                    "R4.individual-file-list",
                    "R4.archive-member-listing",
                ),
            ),
        ),
        ("R5", _rule("R5", ("R5.meaningful-filename",))),
    )
)


_CODE_EXTENSIONS = frozenset({"py", "r", "m", "ipynb", "do", "sas", "sh", "jl", "sql"})
_OPAQUE_CONTAINER_EXTENSIONS = frozenset(
    {"zip", "tar", "tgz", "tbz", "tbz2", "7z", "rar", "iso", "dmg"}
)
_COMPRESSOR_EXTENSIONS = frozenset({"gz", "bz2", "xz", "zst", "lz4", "z", "br"})
_GENERIC_STEM = re.compile(
    r"^(?:data|file|dataset|untitled|new|temp|output|result)(?:[-_ ]?\d*)$",
    re.IGNORECASE,
)
_UUID_STEM = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_HEX_HASH_STEM = re.compile(r"^[0-9a-f]{16,128}$", re.IGNORECASE)
_KNOWN_ACCESSION_STEM = re.compile(
    r"^(?:SRR|ERR|DRR|SRA|ERP|DRP|GSE|GSM|GPL|PRJNA|PRJEB|PRJDB|"
    r"SAMN|SAMEA|SAMD|NCT|PXD|ENCSR|ENCFF|CHEMBL)\d+$|^E-(?:MTAB|GEOD)-\d+$",
    re.IGNORECASE,
)
_UPPER_ACCESSION_STEM = re.compile(r"^(?:[A-Z]{1,12}[-_]?){1,2}\d{3,12}$")


@dataclass(frozen=True)
class _Artifact:
    name: str
    locator: str
    is_directory: bool = False


@dataclass(frozen=True)
class _EvidenceContext:
    source_observed: bool
    files: tuple[_Artifact, ...]
    archive_members: tuple[tuple[str, tuple[_Artifact, ...]], ...]
    wiki_pointers: tuple[str, ...]
    linked_code_repositories: tuple[str, ...]
    declared_manifests: tuple[str, ...]

    @property
    def visible_artifacts(self) -> tuple[_Artifact, ...]:
        members = tuple(
            member
            for _, archive_member_rows in self.archive_members
            for member in archive_member_rows
        )
        return self.files + members


_ENVELOPE_FIELDS = frozenset(
    {
        "source_observed",
        "files",
        "wiki_pointers",
        "linked_code_repositories",
        "declared_manifests",
        "archive_members",
    }
)
_MISSING = object()


def _clean_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must contain strings")
    cleaned = value.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError(f"{field} must not contain empty strings")
    return cleaned


def _pointer(value: Any, *, field: str) -> str:
    if isinstance(value, Mapping):
        for key in ("locator", "uri", "url", "path", "name", "key"):
            candidate = value.get(key)
            if candidate is not None:
                return _clean_text(candidate, field=field)
        raise ValueError(f"{field} mapping requires a locator, uri, url, path, name, or key")
    return _clean_text(value, field=field)


def _pointer_rows(values: Any, *, field: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, Mapping)):
        values = (values,)
    try:
        rows = [_pointer(value, field=field) for value in values]
    except TypeError as exc:
        raise TypeError(f"{field} must be an iterable of pointers") from exc
    return tuple(sorted(set(rows), key=lambda value: (value.casefold(), value)))


def _artifact(value: Any, *, field: str, locator_prefix: Optional[str] = None) -> _Artifact:
    if isinstance(value, Mapping):
        name_value = next(
            (
                value[key]
                for key in ("name", "file_name", "key", "path", "locator", "uri", "url")
                if value.get(key) is not None
            ),
            None,
        )
        if name_value is None:
            raise ValueError(f"{field} mapping requires a name, file_name, key, or path")
        name = _clean_text(name_value, field=field)
        locator_value = next(
            (value[key] for key in ("locator", "uri", "url") if value.get(key) is not None),
            name,
        )
        locator = _clean_text(locator_value, field=field)
        declared_kind = str(value.get("kind") or value.get("type") or "").strip().casefold()
        is_directory = declared_kind in {"directory", "folder"} or name.endswith("/")
    else:
        name = _clean_text(value, field=field)
        locator = name
        is_directory = name.endswith("/")

    if locator_prefix is not None:
        locator = f"{locator_prefix}!/{locator.lstrip('/')}"
    return _Artifact(name=name, locator=locator, is_directory=is_directory)


def _file_rows(values: Any, *, field: str = "files") -> tuple[_Artifact, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, Mapping)):
        values = (values,)
    try:
        rows = [_artifact(value, field=field) for value in values]
    except TypeError as exc:
        raise TypeError(f"{field} must be an iterable of file entries") from exc
    return tuple(sorted(set(rows), key=lambda row: (row.locator.casefold(), row.locator, row.name)))


def _archive_rows(values: Any) -> tuple[tuple[str, tuple[_Artifact, ...]], ...]:
    if values is None:
        return ()

    groups: list[tuple[str, tuple[_Artifact, ...]]] = []
    if isinstance(values, Mapping):
        items = values.items()
    else:
        normalized = []
        for row in values:
            if not isinstance(row, Mapping):
                raise TypeError("archive_members rows must be mappings")
            archive = next(
                (row[key] for key in ("archive", "locator", "path", "name") if row.get(key) is not None),
                None,
            )
            if archive is None or "members" not in row:
                raise ValueError("archive_members row requires archive/locator and members")
            normalized.append((archive, row["members"]))
        items = normalized

    for archive_value, member_values in items:
        archive = _clean_text(archive_value, field="archive_members archive")
        if member_values is None:
            continue
        if isinstance(member_values, (str, Mapping)):
            member_values = (member_values,)
        members = tuple(
            sorted(
                {
                    _artifact(
                        member,
                        field=f"archive_members[{archive}]",
                        locator_prefix=archive,
                    )
                    for member in member_values
                },
                key=lambda row: (row.locator.casefold(), row.locator, row.name),
            )
        )
        groups.append((archive, members))

    return tuple(sorted(groups, key=lambda row: (row[0].casefold(), row[0])))


def _embedded_archive_rows(file_values: Any) -> tuple[tuple[str, tuple[_Artifact, ...]], ...]:
    if file_values is None or isinstance(file_values, str):
        return ()
    if isinstance(file_values, Mapping):
        file_values = (file_values,)
    groups = []
    for row in file_values:
        if not isinstance(row, Mapping) or "members" not in row:
            continue
        archive = next(
            (
                row[key]
                for key in ("locator", "path", "name", "file_name", "key")
                if row.get(key) is not None
            ),
            None,
        )
        if archive is not None:
            groups.append({"archive": archive, "members": row["members"]})
    return _archive_rows(groups)


def _merge_archive_rows(
    *groups: tuple[tuple[str, tuple[_Artifact, ...]], ...]
) -> tuple[tuple[str, tuple[_Artifact, ...]], ...]:
    merged: dict[str, set[_Artifact]] = {}
    for group in groups:
        for archive, members in group:
            merged.setdefault(archive, set()).update(members)
    return tuple(
        (
            archive,
            tuple(
                sorted(
                    members,
                    key=lambda row: (row.locator.casefold(), row.locator, row.name),
                )
            ),
        )
        for archive, members in sorted(
            merged.items(), key=lambda row: (row[0].casefold(), row[0])
        )
    )


def _context(
    evidence: Any,
    *,
    source_observed: Optional[bool],
    wiki_pointers: Any,
    linked_code_repositories: Any,
    declared_manifests: Any,
    archive_members: Any,
) -> _EvidenceContext:
    mapping: Mapping[str, Any] = {}
    files: Any = _MISSING
    inferred_observed = False

    if isinstance(evidence, Mapping):
        mapping = evidence
        unknown = set(mapping) - _ENVELOPE_FIELDS
        if unknown:
            raise ValueError(f"unknown R evidence field(s): {sorted(unknown)}")
        files = mapping.get("files", _MISSING)
        if files is not _MISSING and files is not None:
            inferred_observed = True
        mapped_observed = mapping.get("source_observed")
        if mapped_observed is not None:
            if not isinstance(mapped_observed, bool):
                raise TypeError("source_observed must be bool or None")
            if source_observed is not None and source_observed != mapped_observed:
                raise ValueError("source_observed was supplied with conflicting values")
            source_observed = mapped_observed
    elif evidence is not None:
        files = evidence
        inferred_observed = True

    if source_observed is not None and not isinstance(source_observed, bool):
        raise TypeError("source_observed must be bool or None")

    file_values = None if files is _MISSING else files
    file_rows = _file_rows(file_values)
    explicit_archives = archive_members
    if explicit_archives is None:
        explicit_archives = mapping.get("archive_members")
    archives = _merge_archive_rows(
        _embedded_archive_rows(file_values),
        _archive_rows(explicit_archives),
    )

    def combined_pointers(argument: Any, field: str) -> tuple[str, ...]:
        return _pointer_rows(mapping.get(field), field=field) + _pointer_rows(argument, field=field)

    return _EvidenceContext(
        source_observed=inferred_observed if source_observed is None else source_observed,
        files=file_rows,
        archive_members=archives,
        wiki_pointers=tuple(
            sorted(
                set(combined_pointers(wiki_pointers, "wiki_pointers")),
                key=lambda value: (value.casefold(), value),
            )
        ),
        linked_code_repositories=tuple(
            sorted(
                set(
                    combined_pointers(
                        linked_code_repositories, "linked_code_repositories"
                    )
                ),
                key=lambda value: (value.casefold(), value),
            )
        ),
        declared_manifests=tuple(
            sorted(
                set(combined_pointers(declared_manifests, "declared_manifests")),
                key=lambda value: (value.casefold(), value),
            )
        ),
    )


def _path_for_matching(name: str) -> str:
    return name.split("?", 1)[0].split("#", 1)[0].strip("/")


def _basename(artifact: _Artifact) -> str:
    return PurePosixPath(_path_for_matching(artifact.name)).name


def _parts(artifact: _Artifact) -> tuple[str, ...]:
    return tuple(part.casefold() for part in PurePosixPath(_path_for_matching(artifact.name)).parts)


def _suffix(artifact: _Artifact) -> str:
    name = _basename(artifact)
    return name.rsplit(".", 1)[-1].casefold() if "." in name else ""


def _locators(artifacts: Iterable[_Artifact]) -> list[str]:
    return sorted(
        {artifact.locator for artifact in artifacts},
        key=lambda value: (value.casefold(), value),
    )


def _r1_matches(context: _EvidenceContext) -> dict[str, list[str]]:
    artifacts = context.visible_artifacts

    def names(pattern: str) -> list[str]:
        regex = re.compile(pattern, re.IGNORECASE)
        return _locators(
            artifact
            for artifact in artifacts
            if not artifact.is_directory and regex.search(_basename(artifact))
        )

    return {
        "R1.readme": names(r"^read[-_ ]?me(?:[._ -].*)?$"),
        "R1.documentation-file": names(r"^documentation(?:[._ -].*)?$"),
        "R1.docs-folder": _locators(
            artifact
            for artifact in artifacts
            if any(part in {"docs", "documentation"} for part in _parts(artifact))
        ),
        "R1.data-dictionary": names(r"(?:^|[^a-z])data[-_ ]?(?:dictionary|dict)(?:[^a-z]|$)"),
        "R1.codebook": names(r"(?:^|[^a-z])code[-_ ]?book(?:[^a-z]|$)"),
        "R1.user-guide": names(r"(?:^|[^a-z])user[-_ ]?guide(?:[^a-z]|$)"),
        "R1.protocol-file": names(r"(?:^|[^a-z])protocol(?:[^a-z]|$)"),
        "R1.project-wiki": list(context.wiki_pointers),
    }


def _r2_matches(context: _EvidenceContext) -> dict[str, list[str]]:
    artifacts = context.visible_artifacts
    return {
        "R2.code-file": _locators(
            artifact
            for artifact in artifacts
            if not artifact.is_directory and _suffix(artifact) in _CODE_EXTENSIONS
        ),
        "R2.code-folder": _locators(
            artifact
            for artifact in artifacts
            if any(part in {"code", "scripts"} for part in _parts(artifact))
        ),
        "R2.linked-code-repository": list(context.linked_code_repositories),
    }


def _r3_matches(context: _EvidenceContext) -> dict[str, list[str]]:
    artifacts = tuple(a for a in context.visible_artifacts if not a.is_directory)

    def exact(*names: str) -> list[str]:
        allowed = {name.casefold() for name in names}
        return _locators(a for a in artifacts if _basename(a).casefold() in allowed)

    requirements = _locators(
        artifact
        for artifact in artifacts
        if re.fullmatch(
            r"requirements(?:[-_.][a-z0-9]+)*\.txt",
            _basename(artifact),
            re.IGNORECASE,
        )
    )
    container = _locators(
        artifact
        for artifact in artifacts
        if re.fullmatch(r"dockerfile(?:[._-].+)?", _basename(artifact), re.IGNORECASE)
    )
    package = exact(
        "DESCRIPTION",
        "package.json",
        "renv.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "Pipfile",
        "Pipfile.lock",
        "poetry.lock",
        "Cargo.toml",
        "Project.toml",
        "Manifest.toml",
    )
    return {
        "R3.requirements-file": requirements,
        "R3.environment-file": exact("environment.yml", "environment.yaml"),
        "R3.container-file": container,
        "R3.package-manifest": package,
        "R3.python-project": exact("setup.cfg", "pyproject.toml"),
        # A generic manifest filename is usually repository packaging metadata,
        # not a dependency/package manifest.  This form is accepted only when
        # the repository adapter explicitly declares the pointer as such.
        "R3.declared-manifest": list(context.declared_manifests),
    }


def _is_opaque_container(artifact: _Artifact) -> bool:
    parts = _basename(artifact).casefold().split(".")[1:]
    while parts and parts[-1] in _COMPRESSOR_EXTENSIONS:
        parts.pop()
    return bool(parts) and parts[-1] in _OPAQUE_CONTAINER_EXTENSIONS


def _r4_matches(context: _EvidenceContext) -> dict[str, list[str]]:
    individual = _locators(
        artifact
        for artifact in context.files
        if not artifact.is_directory and not _is_opaque_container(artifact)
    )
    member_locators = sorted(
        {
            member.locator
            for _, members in context.archive_members
            for member in members
            if member.name.strip()
        },
        key=lambda value: (value.casefold(), value),
    )
    return {
        "R4.individual-file-list": individual,
        "R4.archive-member-listing": member_locators,
    }


def _stem(artifact: _Artifact) -> str:
    return _basename(artifact).split(".", 1)[0].strip()


def _meaningful_stem(stem: str) -> bool:
    if len(stem) < 4 or not any(character.isalpha() for character in stem):
        return False
    if _GENERIC_STEM.fullmatch(stem):
        return False
    if _UUID_STEM.fullmatch(stem) or _HEX_HASH_STEM.fullmatch(stem):
        return False
    if _KNOWN_ACCESSION_STEM.fullmatch(stem):
        return False
    if stem == stem.upper() and _UPPER_ACCESSION_STEM.fullmatch(stem):
        return False
    return True


def _r5_matches(context: _EvidenceContext) -> dict[str, list[str]]:
    return {
        "R5.meaningful-filename": _locators(
            artifact
            for artifact in context.visible_artifacts
            if not artifact.is_directory and _meaningful_stem(_stem(artifact))
        )
    }


_MATCHERS = {
    "R1": _r1_matches,
    "R2": _r2_matches,
    "R3": _r3_matches,
    "R4": _r4_matches,
    "R5": _r5_matches,
}


def evaluate_r(
    evidence: Any = None,
    *,
    source_observed: Optional[bool] = None,
    wiki_pointers: Any = (),
    linked_code_repositories: Any = (),
    declared_manifests: Any = (),
    archive_members: Any = None,
) -> "OrderedDict[str, dict[str, Any]]":
    """Evaluate medium-broad R1--R5 forms and retain evidence locators.

    ``evidence`` may be a filename iterable or an envelope with ``files``,
    ``source_observed``, ``wiki_pointers``, ``linked_code_repositories``,
    ``declared_manifests``, and ``archive_members``.  ``archive_members`` may be
    ``{archive_locator: [member, ...]}``; file rows may also carry ``members``.

    A filename iterable, including an empty one, is a completely observed file
    surface.  ``None`` is unavailable.  Set ``source_observed=False`` for an
    explicitly partial harvest: positives remain present while unmatched forms
    remain ``source_missing`` rather than becoming false absences.
    """

    context = _context(
        evidence,
        source_observed=source_observed,
        wiki_pointers=wiki_pointers,
        linked_code_repositories=linked_code_repositories,
        declared_manifests=declared_manifests,
        archive_members=archive_members,
    )
    results: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    for signal_id, rule in R_RULE_REGISTRY.items():
        matches = _MATCHERS[signal_id](context)
        form_id = next((form for form in rule["forms"] if matches.get(form)), None)
        if form_id is not None:
            state = "present"
            locators = matches[form_id]
        else:
            state = "absent" if context.source_observed else "source_missing"
            locators = []
        results[signal_id] = {
            "rule_id": rule["rule_id"],
            "state": state,
            "form_id": form_id,
            "evidence_locators": locators,
        }
    return results


def score_r(filenames: Optional[Iterable[str]]) -> "OrderedDict[str, Optional[bool]]":
    """Compatibility projection: filenames -> ``True``/``False``/``None``."""

    states = evaluate_r(filenames)
    projection = {"present": True, "absent": False, "source_missing": None}
    return OrderedDict(
        (signal_id, projection[result["state"]])
        for signal_id, result in states.items()
    )


def score_sidecar(files_db: str, table: str = "record_files", key: str = "record_id"):
    """Return the compatibility R projection for records present in a sidecar."""

    import duckdb

    connection = duckdb.connect(files_db, read_only=True)
    try:
        rows = connection.execute(
            f"SELECT {key}, file_name FROM {table} WHERE file_name IS NOT NULL"
        ).fetchall()
    finally:
        connection.close()
    by_record: dict[Any, list[str]] = {}
    for record_key, filename in rows:
        by_record.setdefault(record_key, []).append(filename)
    return {record_key: score_r(filenames) for record_key, filenames in by_record.items()}


if __name__ == "__main__":
    files_dir = r"C:\Users\Shuha\projects\misc\share2-tier1\files"
    scored = score_sidecar(os.path.join(files_dir, "openneuro.files.db"))
    count = len(scored)
    print(f"OpenNeuro R scoring: {count} records with files")
    for signal_id in R_RULE_REGISTRY:
        present = sum(rows[signal_id] is True for rows in scored.values())
        absent = sum(rows[signal_id] is False for rows in scored.values())
        missing = sum(rows[signal_id] is None for rows in scored.values())
        percentage = 100 * present / count if count else 0.0
        print(
            f"  {signal_id}: present {present:>4} ({percentage:4.1f}%)  "
            f"absent {absent:>4}  source-missing {missing}"
        )
