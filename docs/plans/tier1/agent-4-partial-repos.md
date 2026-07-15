# Agent 4 — Re-harvest the PARTIAL SHARE 2.0 snapshots to full corpus

**Read first:** `docs/plans/tier1/00-orchestration-and-consolidation-contract.md`.

**Your job:** three repos have only partial local snapshots with ad-hoc,
presence-boolean schemas. Re-harvest each to the FULL production corpus in the
canonical `share_evidence` schema (raw values, not booleans). Your outputs
supersede the old partial files; leave the old ones in place as reference.

## Targets → `C:\Users\Shuha\projects\misc\share2-tier1\snapshots\`

| File | repo_label | Have now | Prod target | API |
| --- | --- | ---: | ---: | --- |
| `sra.db` | `sra` | 50,000 | 644,492 | NCBI Entrez, db=`bioproject` (+`sra` for run/format detail); NCBI API key |
| `dryad.db` | `dryad` | 68,184 | 108,768 | `https://datadryad.org/api/v2/datasets` (paged) |
| `openneuro.db` | `OpenNeuro` | 375 | 1,873 | OpenNeuro GraphQL `https://openneuro.org/crn/graphql` |

Reference the existing partial files in `C:\Users\Shuha\Downloads\`
(`sra.db`, `dryad.db`, `openneuro_full.db`) to see which fields each API exposes —
but re-emit in canonical schema with RAW values so content rules can run.

## Field mapping to `share_evidence`

**SRA (BioProject)** (`captured_signals` ≈ S1,S4,H1,A1; sequence archive, sparse):
- `geographic` ← geo_coverage / sample attributes if present (S1)
- `subjects` ← organism(s); `subject_scheme`="NCBI Taxonomy" (S4)
- `methods` ← platform + assay_type + library strategy/selection (H1)
- `access_status` ← all_public/public_ratio → "open" when fully public (A1)
- outcomes: run_count/sample_count are descriptive, not SHARE outcomes — keep in notes, not scored.
- No license/description/files at BioProject level → NULL. (SRA was 0-signal in
  `0.1.0`; even 3–4 signals here is a large lift.)

**Dryad** (`captured_signals` ≈ S1,S5,H1,H2,H3,H4,A1,A2,A3,E1,E2,E3, + files):
- `geographic` ← `locations` (S1); `ethics` ← `hsi_statement` (S5)
- `methods` ← `methods` (H1); `contributor_orcid` ← `atleast_one_orcid` (H2)
- `org_pid` ← `atleast_one_ror` OR `atleast_one_isni` (H3)
- `references`/`related_publication` ← `relatedPublicationISSN` + `related_works` (H4/E1)
- `related_data` ← `related_works` typed as data (E2)
- `access_status` ← `visibility` (A1); `license` ← Dryad default CC0 → capture the actual license string (A2/A3)
- `funding` ← `funders` (E3)
- Dryad exposes a files API → capture `files` here if cheap, else leave to Agent 5.

**OpenNeuro** (`captured_signals` ≈ S3,S4,S5,H1,H5,A2,A3,E1,E3,E5, + files/R via BIDS):
- `contributors` ← `Authors`/`adminUsers` (S3)
- `subjects` ← `modalities` + `studyDomain` + `species`; `subject_scheme`="BIDS" (S4)
- `ethics` ← `EthicsApprovals` + `affirmedConsent` + `affirmedDefaced` (S5)
- `methods` ← `studyDesign` + `BIDSVersion` + `tasksCompleted` (H1)
- `description` ← `datasetName` + `HowToAcknowledge`/`Acknowledgements` (H5)
- `license` ← `License` (A2/A3)
- `related_publication` ← `openneuroPaperDOI`/`associatedPaperDOI`/`ReferencesAndLinks` (E1)
- `funding` ← `Funding`/`grantFunderName`/`grantIdentifier` (E3)
- `community_standard` ← "BIDS" (declared) (E5)
- OpenNeuro is a BIDS file tree → `files` are highly available (Agent 5 or here).

## Rules
- Canonical `share_evidence` schema, RAW values, NULL when absent.
- RAM-safe streaming to DuckDB; resumable cursor; respect NCBI 10 req/s (with key).
- `.sha256` beside each `.db`; write `registry/<repo>.source.json` with exact
  `repo_label` and achieved `captured_signals` + `coverage_pct` (row_count/prod_target).
- Outcomes never scored. NULL over fabricated defaults.
- Commit scripts to `misc/share2-harvest-partial`.
