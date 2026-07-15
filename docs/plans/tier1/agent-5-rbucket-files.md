# Agent 5 — R-bucket file-list harvest (Reusability is IN SCOPE for 2.0)

**Read first:** `docs/plans/tier1/00-orchestration-and-consolidation-contract.md`.

**Why you exist:** the Reusability bucket (R1–R5) is a first-class part of the
SHARE 2.0 `0.2.0` release. R1–R5 are decided from **depositor-visible
filenames**, and NO metadata snapshot carries a file list. You harvest the file
lists so R becomes evaluable. Without you, 20% of every score (5 of 25 signals)
is stuck unsupported. You are the single most leverage-positive parallel stream.

**Your job:** for every repo whose API exposes a per-record file list, harvest
`{record_id/doi, file_name, file_size, file_format}` into a `record_files`
sidecar DuckDB. Agent 2 left-joins your sidecar to that repo's `share_evidence`
and runs the frozen R detectors (Rc1/Rc3/Rc4/Rc7/Rc8).

## Targets → `C:\Users\Shuha\projects\misc\share2-tier1\files\`

| File | repo_label | API for file lists | Priority |
| --- | --- | --- | --- |
| `zenodo.files.db` | `zenodo` | Zenodo REST `https://zenodo.org/api/records/{id}` → `files[]` (`key`,`size`,`type`) | **HIGH** (1.33M) |
| `dryad.files.db` | `dryad` | Dryad `/api/v2/datasets/{doi}/files` | **HIGH** (109K) |
| `openneuro.files.db` | `OpenNeuro` | OpenNeuro GraphQL snapshot `files` (BIDS tree) | HIGH signal density |
| `geo.files.db` | `geo` | GEO supplementary file names (ftp listing / eutils) | MED (274K) |
| `edi.files.db` | `edi` | EDI EML `entityName`/`physical` file entities | MED (47K) |
| `nasa.files.db` | `nasa` | CKAN `resources[]` (name/format) — may be done by Agent 3 | LOW |
| `figshare.files.db` | `Figshare` | Figshare `/v2/articles/{id}/files` | trivial (63) |

Skip where depositor filenames don't exist: **OpenAIRE** (aggregator, no files),
**SRA** (sequence run accessions, not depositor docs), **ClinicalTrials.gov**
(no files). For those, R stays honestly unsupported — do not fabricate.

## Output schema — table `record_files` (per the contract)

`record_id` TEXT, `doi` TEXT, `file_name` TEXT, `file_size` BIGINT, `file_format` TEXT.

- `record_id`/`doi` MUST match the join key Agent 2 uses (prefer the same id the
  repo's `share_evidence.record_id` uses; also capture `doi` as fallback).
- One row per file. A record with 12 files → 12 rows.
- `file_name` = the depositor-visible name/key (e.g. `README.md`, `analysis.R`,
  `data.zip`). This is exactly what the R detectors read:
  - R1 documentation: readme/codebook/dictionary/guide names
  - R2 analysis code: `.py/.R/.ipynb/...` extensions
  - R3 manifest: `manifest.*`/`datapackage.json`/`checksums.*`
  - R4 transparent packaging: not a lone opaque `.zip/.tar` container
  - R5 meaningful filenames: non-generic basenames ≥4 chars
- **Closed/embargoed records hide files** → capture NOTHING for them (no row).
  Agent 2 treats "no file rows for a supported record" correctly as
  not_evaluable, not absent — so do NOT insert placeholder rows.

## Rules
- RAM-safe: stream file lists to DuckDB per record; never accumulate.
- Respect rate limits (Zenodo especially: token-based, backoff on 429). Resume
  from a checkpointed record cursor — 1.3M Zenodo records is a long pull.
- `.sha256` beside each `.files.db`. Write `registry/<repo>.files.json` per the
  contract: `records_with_files`, `join_key` ("doi" or "record_id"), sha256.
- Never score. Never invent files. Never insert rows for closed records.
- Commit scripts to `misc/share2-harvest-files`.
- Report per repo: records_with_files vs the repo's total, and the join_key used.
