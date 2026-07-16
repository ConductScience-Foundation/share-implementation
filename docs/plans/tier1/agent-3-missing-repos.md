# Agent 3 — Harvest the MISSING SHARE 2.0 snapshots

**Read first:** `docs/plans/tier1/00-orchestration-and-consolidation-contract.md`
(the shared contract). This brief is self-contained but the contract defines the
`share_evidence` schema, receipt format, and drop layout every agent shares.

**Your job:** harvest three repositories that have NO local snapshot, into the
canonical `share_evidence` DuckDB schema, so Agent 2's adapters consume them
uniformly. Raw evidence only — no scoring.

## Targets → write to `C:\Users\Shuha\projects\misc\share2-tier1\snapshots\`

| File | repo_label | Prod target | API (no auth unless noted) |
| --- | --- | ---: | --- |
| `clinicaltrials.db` | `ClinicalTrials.gov` | 570,636 | `https://clinicaltrials.gov/api/v2/studies` (pageToken paging) |
| `geo.db` | `geo` | 273,676 | NCBI Entrez eutils, db=`gds` (esearch→esummary/efetch); **NCBI API key** |
| `nasa.db` | `nasa` | 27,051 | CKAN `https://data.nasa.gov/api/3/action/package_search` |

Use skills `clinicaltrials-database`, `pubmed-database`/`biopython`/`geo-database`.
NCBI + OpenAlex keys are in the api-keys env noted in memory `reference_openalex_api`.

## Field mapping to `share_evidence` (capture RAW values, NULL if absent)

**ClinicalTrials.gov** (`captured_signals` ≈ S1,S2,S4,S5,H1,H4,H5,A1,E1,E3):
- `geographic` ← `protocolSection.contactsLocationsModule.locations[]` (S1)
- `temporal` ← `statusModule.startDateStruct` + `primaryCompletionDateStruct` (S2, collection window — NOT the results-posting date)
- `subjects` ← `conditionsModule.conditions[]` + `keywords[]`; `subject_scheme`="MeSH" where browseModule meshes exist (S4)
- `ethics` ← `oversightModule` (IRB/FDA) + `ipdSharingStatementModule` (S5)
- `methods` ← `designModule` + `armsInterventionsModule` (H1)
- `references` ← `referencesModule.references[]` (H4)
- `description` ← `descriptionModule.briefSummary`/`detailedDescription` (H5)
- `access_status` ← results availability / `hasResults` → "open" vs "restricted" (A1)
- `related_publication` ← references with `pmid` / `type=RESULT` (E1)
- `funding` ← `sponsorCollaboratorsModule` sponsors/collaborators (E3)
- No license, no embargo, no formats, no files → leave NULL / omit from captured_signals.

**GEO (GSE series)** (`captured_signals` ≈ S2,S3,S4,H1,H4,H5,E1,E3, + files via Agent 5):
- `temporal` ← submission/last-update dates (S2 — flag as submission, not ideal collection date; capture but note)
- `contributors` ← series contributors (S3)
- `subjects` ← organism + `gdsType`/keywords; `subject_scheme`="NCBI Taxonomy" for organism (S4)
- `methods` ← `overall_design` + `summary` methods text (H1)
- `references` / `related_publication` ← linked PubMed IDs (H4/E1)
- `description` ← series `summary`/`title` (H5)
- `funding` ← grant info if in the record (E3, often absent → NULL)
- supplementary file NAMES exist in GEO → capture into `files` if easy, else leave for Agent 5.

**NASA (CKAN)** (`captured_signals` ≈ S1,S4,H5,A1,A2,A5,E3, + files):
- `geographic` ← spatial extent if present (S1)
- `subjects` ← `tags[]`/`groups[]`; `subject_scheme`="NASA GCMD" if applicable (S4)
- `description` ← `notes` (H5)
- `access_status` ← always public catalog → "open" (A1)
- `license` ← `license_id`/`license_title` (A2/A3)
- `formats` ← `resources[].format` (A5)
- `files` ← `resources[]` as {name:`resources[].name`, format:`resources[].format`} (R1–R5!)
- `funding` ← organization if a funder (E3, weak → NULL if unclear)

## Rules
- Stream to DuckDB in bounded batches (RAM-safe). Resume from a checkpointed
  cursor (571K CT studies is a long pull).
- Respect rate limits: NCBI 10 req/s WITH key; CT v2 be polite, backoff on 429/5xx.
- NULL over fabricated defaults. Outcomes (citation_count/views/downloads)
  captured separately, NEVER scored.
- Emit `<repo>.db.sha256`. Write `registry/<repo>.source.json` per the contract,
  including the exact `repo_label` and the `captured_signals` list you achieved.
- Report row_count vs prod_target and which signal columns you populated.
- Commit your harvest scripts to a git repo (`misc/share2-harvest-missing`).
