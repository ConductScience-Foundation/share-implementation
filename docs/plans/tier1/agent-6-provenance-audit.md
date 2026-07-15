# Agent 6 — Provenance & guardrail audit of the existing snapshots

**Read first:** `docs/plans/tier1/00-orchestration-and-consolidation-contract.md`.

**Why you exist:** the two FULL existing snapshots — `openaire.db` (73.4M) and
`zenodo_tiered_full (2).db` (1.33M) — pre-reduced many fields to presence
booleans (`has_subjects`, `has_descriptions`; Zenodo `subjects:false`,
`grants:false`, etc.). The release rules forbid turning an **importer-default
`false`** into an observed negative. Before Agent 2 trusts a boolean as evidence,
you verify each one is **observed presence**, not a default. Your output decides,
per field, whether that signal is `supported` (trustable) or must be downgraded
to `not_evaluable` in the pledge. This protects the whole release's honesty.

**Your job:** for each presence-boolean field in the two snapshots, determine
whether `true`/`false` reflects a real per-record depositor choice or an importer
artifact, and write a verdict Agent 2 folds into each pledge's evidence policy.

## Inputs (read-only)
- `C:\Users\Shuha\Downloads\openaire.db` — cols incl `has_descriptions`,
  `has_subjects`, `has_contributors`, `has_geoLocations`, `has_language`,
  `has_version`, `formats`, `best_access_right_label`, `license`.
- `C:\Users\Shuha\Downloads\zenodo_tiered_full (2).db` — raw `keywords`,
  `description`, `license_id`, `access_right`, `version`, `language`, `method`,
  `authors`; booleans `subjects`, `dates`, `locations`, `grants`,
  `contributors`, `related_identifiers`, `reference`, `alternate_identifiers`.
- Cross-check against the rich raw Zenodo sample with full metadata + files:
  `C:\Users\Shuha\projects\sharescore\.data\corpus\zenodo_full.jsonl.gz` (~20K).

## Method
1. **Distribution sanity:** per boolean field, compute true/false/null rates.
   A field that is uniformly `false` (or uniformly `true`) across the corpus is a
   red flag for an importer default rather than an observed signal.
2. **Ground-truth spot check (Zenodo):** for a random sample of DOIs, compare the
   snapshot boolean to the raw Zenodo API record (or the local JSONL sample /
   `https://zenodo.org/api/records/{id}`). Does `subjects:false` truly mean the
   depositor supplied no subjects, or did the importer drop the field?
3. **OpenAIRE cross-check:** sample DOIs against the OpenAIRE Graph API to confirm
   `has_descriptions`/`has_subjects`/`has_contributors` track the real record.
4. **Access/license realism:** confirm `best_access_right_label`/`license`
   (OpenAIRE) and `access_right`/`license_id` (Zenodo) carry real values, and
   that null means "not stated" (→ source_missing), not "closed".

## Output → `C:\Users\Shuha\projects\misc\share2-tier1\audit\`
One JSON object per (repo, field) appended to `<repo>.provenance.json`
(array), per the contract:
```json
{ "repo_label": "OpenAIRE", "field": "has_subjects", "signal": "S4",
  "true_rate": 0.617, "false_rate": 0.383, "null_rate": 0.0,
  "verdict": "observed_presence" | "importer_default" | "ambiguous",
  "recommended_support": "supported" | "not_evaluable",
  "sample_n": 5000, "evidence": "matched raw Graph on 4,930/5,000 sampled DOIs" }
```
Also emit a one-page `audit/SUMMARY.md`: which signals Agent 2 may safely mark
`supported` for OpenAIRE and Zenodo, and which must be `not_evaluable`.

## Rules
- Read-only. Never modify the snapshots or the production DB.
- Respect API rate limits on ground-truth checks; sample, don't crawl the corpus.
- Default to caution: if a boolean's provenance is `ambiguous`, recommend
  `not_evaluable` — an honest gap beats a fabricated signal.
- Commit scripts to `misc/share2-audit`.
