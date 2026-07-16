# SHARE 2.0 Tier-1 re-harvest — parallel orchestration & consolidation contract

**Goal:** rescore the full ShareScore corpus (76,402,788 records, 11 repos) under
the frozen `2.0.0-beta.1` rubric against *rich* per-repo snapshots, producing a
new immutable score release `0.2.0` that recovers the ~60M "not evaluable"
records without touching release `0.1.0` or the frozen rubric.

Five agents run in parallel. This document is the contract that lets their
independent outputs consolidate with zero coordination. **No agent reads another
agent's output. Every artifact has exactly one writer.**

## Release scope — DECIDED 2026-07-15: R is decoupled

- **`0.2.0` = S/H/A/E across all 11 repos, shipped now.** Signals R1–R5 are
  marked `unsupported` for every repo in `0.2.0` (no repo has file evidence at
  compose time). This is a release-scope choice, recorded in each pledge; it is
  NOT a claim that files are absent.
- **`0.3.0` adds R** when the file harvest completes. It flips R1–R5 to
  supported/evaluable per repo and never rewrites `0.2.0`.
- **Critical path for `0.2.0` today:** the missing *metadata* (CT, GEO, SRA, full
  Dryad) + Agent 6's OpenAIRE boolean provenance audit + Agent 2 compose. The
  Zenodo file crawl (weeks) is explicitly OFF this path — it feeds `0.3.0`.
- Consequence: Agent 5 runs in the background for `0.3.0`; Agent 6 is now on the
  critical path because OpenAIRE (96% of corpus) is S/H/A/E-only and its scored
  rate depends on the boolean verdicts.

## Agent roster

| Agent | Job | Reads | Writes |
| --- | --- | --- | --- |
| **1** | Serve release `0.1.0`; later prep Azure scoring clone/disk | prod | live site / infra |
| **2 (me)** | Adapters + pledges v2 + compose `0.2.0`; score OpenAIRE, Zenodo, EDI, Figshare, OSF | all receipts + snapshots | score artifacts, `0.2.0` release |
| **3** | Harvest MISSING repos: ClinicalTrials.gov, GEO, NASA | source APIs | `*.db` + source receipts |
| **4** | Re-harvest PARTIAL repos to full: SRA, Dryad, OpenNeuro | source APIs | `*.db` + source receipts |
| **5** | R-bucket file-list harvest (Zenodo, Dryad, OpenNeuro, others) | file APIs | `*.files.db` + files receipts |
| **6** | Provenance/guardrail audit of existing OpenAIRE+Zenodo snapshots | existing `*.db` | audit reports |

Agents 3, 4, 5, 6 are fully independent and can start immediately. The only join
point is Agent 2's final compose step, which waits for the receipts.

## Shared drop layout (single-writer, no collisions)

Root: `C:\Users\Shuha\projects\misc\share2-tier1\`  (git init; `.db` gitignored, JSON committed)

```
share2-tier1/
  snapshots/        <repo>.db            (Agents 3,4 — canonical share_evidence table)
                    <repo>.db.sha256
  files/            <repo>.files.db      (Agent 5 — record_files table)
                    <repo>.files.db.sha256
  registry/         <repo>.source.json   (Agent 3/4/2 — ONE writer per repo)
                    <repo>.files.json    (Agent 5 — ONE writer per repo)
  audit/            <repo>.provenance.json (Agent 6)
```

Existing full snapshots stay where they are (`C:\Users\Shuha\Downloads\openaire.db`,
`zenodo_tiered_full (2).db`); their receipts point at those absolute paths. Do
not move 13 GB of data.

## Canonical snapshot schema — table `share_evidence`

Agents 3, 4, and 5's sidecars produce THIS schema so Agent 2 reads every repo
identically. Keep RAW values (string/JSON), not presence booleans — content
rules (license permissiveness, controlled-vocabulary subjects) need them.

| Column | Type | SHARE signal | Notes |
| --- | --- | --- | --- |
| `record_id` | TEXT | identity | native id; unique per row |
| `repository` | TEXT | identity | exact repo label (see label table) |
| `doi` | TEXT | identity | nullable |
| `geographic` | JSON | S1 | spatial coverage / study sites |
| `temporal` | JSON | S2 | COLLECTION dates — never publication date |
| `contributors` | JSON | S3 | contributors + roles |
| `subjects` | JSON | S4 | subject terms |
| `subject_scheme` | TEXT | S4 | vocabulary name (MeSH, DwC…) if any |
| `ethics` | TEXT | S5 | ethics/consent/IRB/IPD statement |
| `methods` | TEXT | H1 | methods/protocol/overall-design |
| `contributor_orcid` | BOOLEAN | H2 | any contributor ORCID present |
| `org_pid` | BOOLEAN | H3 | any ROR/GRID/ISNI present |
| `references` | JSON | H4 | structured references |
| `description` | TEXT | H5 | abstract/summary/description |
| `access_status` | TEXT | A1 | open / embargo / restricted / closed |
| `license` | TEXT | A2/A3 | raw license id or string |
| `embargo_date` | DATE | A4 | active embargo end date if any |
| `formats` | JSON | A5 | file formats / MIME types |
| `related_publication` | JSON | E1 | linked article DOI/PMID |
| `related_data` | JSON | E2 | related dataset/software links |
| `funding` | JSON | E3 | funder/grant ids |
| `version` | TEXT | E4 | version id / relation |
| `community_standard` | TEXT | E5 | declared standard (BIDS, DwC…) |
| `files` | JSON | R1–R5 | array of {name,size,format} if exposed |
| `citation_count` | BIGINT | — | OUTCOME — reported, never scored |
| `views` | BIGINT | — | OUTCOME — reported, never scored |
| `downloads` | BIGINT | — | OUTCOME — reported, never scored |

**NULL semantics (critical for honest coverage):**
- A column is `NULL` when the value was not present for that record → adapter
  treats it as `source_missing` *within a supported signal*.
- Whether the repo supports a signal AT ALL is declared once, at repo level, in
  the receipt's `captured_signals`. A signal absent from `captured_signals` is
  `unsupported` for the whole repo. This is the supported vs. source_missing vs.
  absent distinction the release requires — never collapse them.

## File sidecar schema — table `record_files` (Agent 5)

| Column | Type | Notes |
| --- | --- | --- |
| `record_id` | TEXT | joins to share_evidence.record_id |
| `doi` | TEXT | fallback join key |
| `file_name` | TEXT | depositor-visible filename |
| `file_size` | BIGINT | bytes, nullable |
| `file_format` | TEXT | extension/MIME, nullable |

## Receipt schemas (the glue Agent 2 consolidates on)

`registry/<repo>.source.json` (written once by the harvesting agent):
```json
{
  "repo": "clinicaltrials",
  "repo_label": "ClinicalTrials.gov",
  "snapshot_path": "C:\\Users\\Shuha\\projects\\misc\\share2-tier1\\snapshots\\clinicaltrials.db",
  "table": "share_evidence",
  "sha256": "<hex>",
  "row_count": 570636,
  "prod_target": 570636,
  "coverage_pct": 100.0,
  "captured_signals": ["S1","S2","S4","S5","H1","H4","H5","A1","A2","A3","A4","E1","E3"],
  "harvest_date": "2026-07-15",
  "api_base": "https://clinicaltrials.gov/api/v2/studies",
  "notes": "IPD-sharing statement -> S5; sponsors -> E3; locations -> S1"
}
```

`registry/<repo>.files.json` (Agent 5):
```json
{ "repo_label": "Zenodo", "files_path": "...\\files\\zenodo.files.db",
  "table": "record_files", "sha256": "<hex>", "records_with_files": 812345,
  "join_key": "doi", "harvest_date": "2026-07-15" }
```

`audit/<repo>.provenance.json` (Agent 6):
```json
{ "repo_label": "OpenAIRE", "field": "has_subjects",
  "verdict": "observed_presence", "evidence": "non-null in source graph, not an importer default",
  "sample_n": 5000, "notes": "..." }
```

## Exact repo labels (MUST match — case-sensitive)

`openaire`, `zenodo`, `sra`, `ClinicalTrials.gov`, `geo`, `dryad`, `edi`,
`nasa`, `OpenNeuro`, `Figshare`, `OSF`. These are the production eligibility
labels; the release composes one run per label, so a mismatched label breaks
consolidation.

## How Agent 2 consolidates (the join)

1. Glob `registry/*.source.json`. When all 11 labels have a source receipt, the
   corpus is ready (before that, compose partial for the ready repos).
2. For each repo: load its snapshot's `share_evidence` table (OpenAIRE/Zenodo via
   a per-repo translation; all others already canonical), left-join its
   `record_files` sidecar if a files receipt exists.
3. Run the frozen detectors (`share2val/measure`) per record → supported/
   evaluable/passed masks, using `captured_signals` as the supported mask and
   column-NULL as source_missing.
4. Emit `record-scores-csv-v1` artifacts (existing pipeline), reconcile
   `eligible = scored + unsupported + not_evaluable + failed` per repo.
5. Compose score release `0.2.0` under rubric `2.0.0-beta.1`; publish onto Agent
   1's sidecar tables via the active-pointer swap. `0.1.0` is untouched.

## Hard rules for every agent

- Never modify the frozen rubric JSON or its `semantic_contract_sha256`.
- Never write to the production DB, the Azure worker, or the
  `share2-production-scoring` worktree (Agent 1 owns it).
- Never compute a SHARE score in a harvest agent — raw evidence only.
- Never let an outcome metric (citations/views/downloads) feed a signal.
- Prefer NULL over a fabricated default; a default false is not observed absence.
- Emit `.sha256` beside every `.db`; record harvest provenance.
- RAM-safe on 32 GB: stream to DuckDB in bounded batches; never hold a repo in memory.
