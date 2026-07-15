# SHARE Implementation

Reference scoring code and reproducibility artifacts for the SHARE framework.

- Component version: `0.5.0`
- Result contract: `1.0.0`
- Candidate rubric: `2.0.0-beta.1`
- Candidate status: validated candidate, not adopted, not live

This repository now keeps three paths deliberately separate:

1. `scoring/share2_candidate.py` is the opt-in aggregator for the exact SHARE `2.0.0-beta.1` contract. It scores caller-supplied terminal signal decisions and does not claim to derive them from repository records.
2. `scoring/normalized_production_snapshot.py` is the conservative adapter for
   the restored, flattened ShareScore `records` table. It awards only signals
   the pinned repository policy can still prove.
3. `scoring/rescore_unified.py` is the historical inline-mapping prototype. Its filenames and numerical artifacts are preserved for reproducibility, but it is not the SHARE 2.0 candidate scorer.

The `0.5.0` OpenAIRE native pilot is a fourth, deliberately isolated path. It
reads richer OpenAIRE Graph `10.6.0` fields only after an exact join to the
frozen `0.1.0` eligibility IDs. It does not replace the normalized production
adapter or modify any score release.

## Repository ecosystem

| Repository | Purpose | URL |
|---|---|---|
| `sharescore` | Candidate contract, validation evidence, and website | https://github.com/ShuhanCS/sharescore |
| `share-framework` | Framework specification | https://github.com/ConductScience-Foundation/share-framework |
| `share-pledges` | Repository signal mappings | https://github.com/ConductScience-Foundation/share-pledges |
| `share-implementation` | Candidate aggregation plus legacy scoring and validation artifacts | https://github.com/ConductScience-Foundation/share-implementation |

The unpublished `share-framework` name is not a PyPI runtime dependency of this repository.

## Install

Python 3.9 or later is required.

```bash
python -m pip install -r requirements.txt
```

For tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For the optional OpenAIRE BigQuery pilot dependencies:

```bash
python -m pip install -r requirements-openaire-native.txt
```

## OpenAIRE native-evidence pilot

`scoring/openaire_native.py` evaluates only seven defensible native signals:
S4, H2, H5, and A1-A4. The exact evidence rules are pinned in
`contracts/openaire-native-evidence-1.0.0.json`. Eighteen other signals remain
explicitly unsupported. The adapter does not infer openness from namespaces or
URLs, does not use publication or collection dates as embargo evidence, and
does not query the OpenAIRE relations table.

The aggregate pilot validates a caller-owned frozen-ID table before reporting
coverage. It has no full-export command. Run the free dry run first:

```bash
python -m scoring.pilot_openaire_native \
  --billing-project conductscience \
  --frozen-table conductscience.share2_native_pilot.frozen_openaire_ids_0_1_0 \
  --frozen-manifest-sha256 81ed4fe1ba75afa37f9138825a21fdd1499783c3bd5dccbcd39d9405feb972f2 \
  --run-id openaire-native-coverage-20260715 \
  --evaluation-time 2026-07-15T15:10:45Z \
  --output-dir results/openaire-native-pilot \
  --dry-run-only
```

Only after reviewing the receipt, resume the identical checkpoint without
`--dry-run-only`. The two paid queries share one cumulative `$2.00` byte
ceiling. At the pinned run, BigQuery projected `$0.597955` and billed
`$0.597960`.

The exact join matched `68,074,998` of `73,442,068` frozen IDs
(`92.692104%`). It did not find `5,367,070` IDs in the pinned native table, so
the canonical receipt is `blocked` and no full extraction was attempted. The
largest unmatched namespaces were `doi_dedup___` (`1,959,409`) and
`doi_________` (`1,696,150`). These are observations, not permission to infer
aliases; a complete native rescore needs a separately governed, versioned
crosswalk or a source snapshot that contains the historical IDs.

Source documentation is pinned at:

- https://graph.openaire.eu/docs/10.6.0/data-model/entities/research-product/
- https://graph.openaire.eu/docs/cloud-access/
- https://vocabularies.coar-repositories.org/access_rights/

## Score explicit SHARE 2.0 beta decisions

Create a JSON object whose keys are candidate signal IDs and whose values are:

- `true`: present, four points;
- `false`: evaluable but absent, zero points;
- `null`: not evaluable, zero points;
- an omitted key: source evidence is missing, zero points;
- `"unsupported"`, `"not_evaluable"`, `"source_missing"`, or `"failed"`:
  an explicit zero-point terminal state.

| State | Meaning | Points |
| --- | --- | ---: |
| `present` | The source evidence satisfies the signal decision. | 4 |
| `absent` | The signal is evaluable and the evidence does not satisfy it. | 0 |
| `unsupported` | The repository adapter cannot measure this signal. | 0 |
| `not_evaluable` | A related field exists but its meaning, provenance, or record value cannot decide the signal. | 0 |
| `source_missing` | Required source evidence is missing from the record or snapshot. | 0 |
| `failed` | Evaluation was attempted but did not complete successfully. | 0 |

Example `decisions.json`:

```json
{
  "S1": true,
  "S2": false,
  "R1": true,
  "R2": null,
  "E3": true
}
```

Score it explicitly:

```bash
python -m scoring.share2_candidate decisions.json
```

Or call the Python API:

```python
from scoring.share2_candidate import score_candidate_signals

result = score_candidate_signals({
    "S1": True,
    "S2": False,
    "R1": True,
    "R2": None,
    "E3": True,
})

print(result["scoring"]["share_score"])  # 12.0
print(result["rubric"]["version"])       # 2.0.0-beta.1
print(result["rubric"]["status"])        # validated_candidate
```

The scorer also accepts a strict per-record envelope with evidence receipts and
reported outcomes:

```json
{
  "record_id": "10.1234/example",
  "repository_id": "example-repository",
  "signals": {
    "S1": {
      "state": "present",
      "evidence": [{
        "kind": "source_field",
        "source": "https://example.org/api/records/123",
        "locator": "$.metadata.spatial"
      }]
    },
    "S2": "unsupported",
    "H1": "failed"
  },
  "reported_unscored": {
    "view_count": 12000,
    "citations": 18
  }
}
```

Canonical outcome names and documented count aliases are normalized but never
scored. Detector IDs such as `Rc1`, unknown top-level or nested fields,
malformed evidence receipts, invalid counts, invalid states, and conflicting
outcome aliases are rejected. The generic scorer does not inspect raw records.
The separate normalized production adapter described below supplies
conservative terminal decisions.

| Canonical outcome | Accepted input names |
| --- | --- |
| `views` | `views`, `view_count` |
| `downloads` | `downloads`, `download_count` |
| `citations` | `citations`, `citation_count` |
| `derivatives` | `derivatives`, `derivative_count`, `derived_count` |
| `mentions` | `mentions`, `mention_count` |

Aliases normalize to the canonical name. Supplying aliases for the same
outcome with different values is an error.

Every successful call emits the canonical result contract at
`contracts/share-score-result-1.0.0.json`, with all 25 terminal states,
evidence receipts, fixed score math, per-bucket counts, producer identity,
rubric fingerprints, record identity, and normalized outcomes. The result
schema SHA-256 is
`15511852313787f6015fecdcc2a009353d9ce4015cb794d3b631595367a78b3e`.

An evidence receipt requires `kind` and `source`; it may also carry `locator`,
`observed_at`, `sha256`, and `note`. Canonical results emit all six receipt
fields, using `null` for omitted optional values, and reject additional fields.
Allowed kinds are `source_field`, `source_file`, `api_response`, `detector`,
`policy`, `error`, and `other`.

## Candidate scoring contract

SHARE `2.0.0-beta.1` has 25 binary signals across five buckets. Every present signal contributes four points.

```text
SHARE = 4 × signals present
      = 100 × signals present / 25
```

| Bucket | Name | Signals | Maximum |
|---|---|---:|---:|
| S | Stewardship | 5 | 20 |
| H | Harmonization | 5 | 20 |
| A | Access | 5 | 20 |
| R | Reusability | 5 | 20 |
| E | Engagement | 5 | 20 |

Absent, unsupported, not-evaluable, source-missing, and failed signals score
zero without shrinking the denominator. Outcome metrics remain reportable but
unscored.

The vendored contract is the canonical machine-readable rendering of the frozen candidate evidence at `contracts/share-rubric-2.0.0-beta.1.json`. It includes:

- evaluation signal fingerprint `2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012`;
- semantic contract fingerprint `f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8`;
- frozen-evidence commit and validation receipts;
- explicit `adopted: false` and `live: false` state.

Upstream source branch: https://github.com/ShuhanCS/sharescore/tree/codex/share2-founding-validation

## Normalized production adapter

Component `0.4.0` introduced a deterministic adapter for a restored PostgreSQL
`records` export. Its source and policy identities are pinned:

| Contract | Version | SHA-256 |
| --- | --- | --- |
| Normalized source schema | `1.0.0` | `59a0c98aea60bc819bc1e161a5ac6382b11fe208ae84b64ef2e80813796e98e6` |
| Source transport/numeric audit | `1.0.0` | `f736cffe465f8f9a558b4cfde08ebee7b8bcc69c8617a446a7a547fa03452659` |
| Repository policies | `1.0.0` | `6c9f5ceb5c02bbf71b91ac888f902369265beaa420b014f06e4270ac9eaba2fa` |
| Pledge mapping receipt | `1.0.0` | `5f5d759342b3b7d3b5a390aaabc3b714a84e077660961a558425b9f9dea246dc` |
| OpenAIRE exact open-mapping registry | `1.0.0` | `e3eaae114b03d5235734c2b30facc4ca417949b5f1dce59f8b7d4a36e79da348` |
| Deterministic adapter identity | `1.1.0` | `f9f2e23b6f98f5b782421756002fa3ecb8f3d9e3c7b2a40357d8ba4226f07604` |
| Deterministic scorer identity | `0.5.0` | `a237b3b5d76d709e009adbbcf0f845bff5f82f74687cf4ebbe43fb4643105ca7` |

The source row must retain `records.id` and `records.repository`. Database `id`
is used verbatim as both backend `record_id` and `source_record_key`; DOI,
publication date, title, and keywords are nullable and never synthesized.

The adapter has explicit policies for ClinicalTrials.gov, Dryad, EDI, Figshare,
GEO, NASA, OpenAIRE, OpenNeuro, OSF, SRA, and Zenodo. Figshare, OSF, and SRA
use deterministic all-unsupported fallbacks because the flattened rows do not
retain sufficient native provenance. Other policy ceilings range from 8 to 24
points. These are fixed-denominator ceilings, not normalized scores.

The policy preserves all 45 `not_evaluable` mappings from pledge content
`2.0.0-beta.1`; they are not collapsed into `unsupported`. Ceilings count only
versioned executable rules. The checked-in mapping receipt freezes each
repository partition, rule ID, and pledge mapping digest independently of a
sibling checkout.

Missing or null evidence becomes `source_missing`. Importer-default `false`
becomes `not_evaluable` unless a source-specific policy proves otherwise.
Views, downloads, citations, influence, impulse, and all legacy score columns
are ignored by score decisions. The pinned 76,402,788-row audit found zero
non-finite float values and 58 negative `age` values; signed ages are accepted
and ignored. Raw file evidence is absent, so R1-R5 remain
unsupported except OpenNeuro R1 when `has_readme=true` is retained as a
source-specific positive receipt.

Executable rules are conservative and deterministic: placeholder-only
descriptions fail; access uses the frozen six-state vocabulary; A4 requires an
open/public state plus an explicitly null or blank `embargo_date`; GEO S4 reads
only the ordered source-Type slot at `keywords[1]`; and OpenNeuro E4 requires a
source-native versioned dataset DOI.

Adapter `1.1.0` adds one OpenAIRE-only exact registry. After case-folding and
whitespace normalization, it maps exactly 34 audited license strings and the
access value `embargo`; punctuation, URL paths, queries, and fragments are not
rewritten or matched by substring. The 34 license entries cover 740,112
observed records; 57 were already matched by the `1.0.0` Creative Commons URL
parser, so 740,055 are newly recognized. The access alias makes another 885
currently not-evaluable records scorable, for a projected net uplift of
740,940. PDM, RightsStatements.org In Copyright, HAL copyright,
public-domain-mark, and all other audited governance values remain not
evaluable. No other repository adapter consults this registry.

Score one row through the Python API:

```python
from scoring.normalized_production_snapshot import score_normalized_record

canonical_result, compact = score_normalized_record(
    {
        "id": "cm123",
        "repository": "zenodo",
        "doi": None,
        "description": "A substantive depositor description ...",
        "access_right": "open",
        "embargo_date": None,
        "license_tag": "cc-by-4.0",
    },
    "zenodo",
)
```

### Production psql export and bounded CSV shards

Do not pipe `COPY ... TO STDOUT` text directly into a JSON parser. PostgreSQL
COPY text encoding doubles JSON backslashes and can silently change newline,
tab, and path values. Export one repository with `psql` in unaligned,
tuples-only mode, UTF-8 encoding, and byte-stable C-collation order instead.
`-t` removes headers and footers; `-X` prevents local psql configuration from
changing output:

```bash
set -o pipefail
export PGCLIENTENCODING=UTF8

psql "$DATABASE_URL" -X -qAt -P pager=off -v ON_ERROR_STOP=1 \
  --command "SELECT row_to_json(r)::text FROM records AS r WHERE r.repository = 'openaire' ORDER BY r.id COLLATE \"C\" ASC" |
python -m scoring.shard_production_snapshot \
  --output-dir openaire-source-shards \
  --manifest openaire-source-shards.manifest.json \
  --repository openaire \
  --shard-count 1024 \
  --expected-count <canonical-repository-count> \
  --source-snapshot-ref <snapshot-ref> \
  --source-manifest-uri <canonical-source-manifest-uri> \
  --source-manifest-sha256 <64-hex-digest>
```

The splitter sends the exact UTF-8 `records.id` through SHA-256, interprets the
digest as an unsigned big-endian integer, and applies modulo `shard_count`.
It compares IDs by their exact UTF-8 bytes, matching PostgreSQL
`COLLATE "C"`; every output shard therefore retains the same order. It streams
with bounded buffers and publishes manifest contract `1.0.1`, bound to the
canonical source-manifest URI/hash, with input and per-shard row counts, byte
counts, SHA-256 checksums, and a coverage reconciliation. A malformed,
duplicate, out-of-order, wrong-repository, or truncated stream prevents final
shard and manifest publication. `set -o pipefail` also preserves the upstream
`psql` failure status.

Each score invocation consumes one resulting shard and writes the exact
backend `record-scores-csv-v1` header:

```text
score_run_id,record_id,shard_index,source_record_key,status,total_score,stewardship_score,harmonization_score,access_score,reusability_score,engagement_score,supported_mask,evaluable_mask,passed_mask,source_missing_mask,failed_mask,evidence_ref,evidence_sha256,score_digest,error_code,error_ref
```

Example:

```bash
python -m scoring.score_production_snapshot openaire-0007.jsonl \
  --output openaire-0007.scores.csv \
  --manifest openaire-0007.manifest.json \
  --repository openaire \
  --score-run-id <backend-score-run-id> \
  --shard-index 7 --shard-count 1024 --expected-count <exact-count> \
  --partition-algorithm sha256-record-id-mod-v1 \
  --source-snapshot-ref <snapshot-ref> \
  --source-manifest-uri <source-manifest-uri> \
  --source-manifest-sha256 <64-hex-digest> \
  --eligibility-manifest-uri <eligibility-manifest-uri> \
  --eligibility-manifest-sha256 <64-hex-digest> \
  --pledge-uri <pledge-uri> --pledge-version 2.0.0-beta.1 \
  --pledge-sha256 <64-hex-digest>
```

The runner is record-streaming, validates strict sorted uniqueness, checkpoints
durable byte offsets, resumes without duplicating rows, writes keyed malformed
records as terminal failures, independently verifies hash-shard membership,
and publishes only after coverage reconciles:

```text
expected = scored + unsupported + not_evaluable + failed
```

In the masks, pledge-level `not_evaluable` signals are supported but not
evaluable. For malformed records, only executable-rule bits enter
`failed_mask`; policy-level not-evaluable bits retain their distinction.

The manifest records exact row/byte counts and SHA-256 checksums for input,
CSV, dead letter, source/eligibility manifests, policy, pledge, rubric, scorer,
and adapter. Full canonical evidence JSONL is disabled by default; a bounded
canary may opt in with `--evidence-output` and `--evidence-limit` (maximum
10,000 rows).

Predeclared range shards remain supported with
`--partition-algorithm predeclared-id-range-v1`, `--lower-bound`, and
`--upper-bound`. The chosen partition algorithm and deterministic shard key are
recorded in every score manifest.

## Legacy methodology prototype

The historical engine remains available for reproducing earlier development artifacts:

```bash
export SHARE_DATA_DIR=/path/to/legacy/data

python scoring/rescore_unified.py
python scoring/rescore_unified.py zenodo
python scoring/rescore_unified.py --fillrates
python validation/validate_v2.py
python validation/consistency_validation.py
```

These commands require external databases that are not committed to this repository. The engine contains inline mappings for Zenodo, Dryad, OpenAIRE, OpenNeuro, SRA, ClinicalTrials.gov, and GEO. It does not automatically consume `share-pledges`, and it does not implement the SHARE 2.0 candidate adapters.

Historical filenames such as `unified_scores_v2.json` and `results/validation_v2.json` are retained to avoid breaking references. Their metadata and documentation identify them as legacy prototype artifacts.

## Live platform boundary

The public API continues to describe the live rubric, not this non-adopted candidate. Do not compare candidate results with live scores as if they were the same version.

- Live platform: https://sharescore.org/
- API documentation: https://api.sharescore.org/docs

## Structure

```text
contracts/
  share-rubric-2.0.0-beta.1.json  # Exact upstream candidate contract
  share-score-result-1.0.0.json    # Canonical per-record result schema
  normalized-production-snapshot-1.0.0.json # Restored records export schema
  normalized-production-source-audit-1.0.0.json # Transport/numeric preflight
  normalized-production-policies-1.0.0.json # Per-repository evidence rules
  openaire-open-mapping-registry-1.0.0.json # Exact audited OpenAIRE aliases
  share-pledge-mapping-receipt-1.0.0.json # Frozen pledge parity projection
scoring/
  result_contract.py              # Canonical input/result semantics
  share2_candidate.py             # Opt-in terminal-state aggregation
  normalized_production_snapshot.py # Conservative record adapter and masks
  score_production_snapshot.py      # Streaming backend CSV shard runner
  shard_production_snapshot.py      # raw psql JSONL to bounded hash shards
  rescore_unified.py              # Historical inline-mapping prototype
tests/
  fixtures/                       # Cross-repository contract-parity cases
    openaire_open_mapping_cases.json # Positive counts and exact near misses
  test_normalized_production_snapshot.py # Repository policy fixtures
  test_production_snapshot_batch.py # CSV/mask/checkpoint integration
  test_production_snapshot_sharding.py # psql transport and partition vectors
  test_result_contract.py         # Canonical result and strict-input checks
  test_share2_candidate.py        # Offline candidate and legacy checks
validation/
  validate_v2.py                  # Historical prototype validation
  consistency_validation.py       # Historical consistency analysis
results/
  validation_v2.json              # Historical pre-computed output
data/
  README.md                       # External legacy data inventory
```

## Reproducibility

See `REPRODUCIBILITY.md` for contract-integrity checks, candidate scoring, tests, and the separate legacy-data workflow.

## License

Apache 2.0.

## Citation

He S, He YH, Corscadden L. SHARE Framework: A Universal Data Sharing Quality Score. ConductScience Foundation, 2026. https://sharescore.org/
