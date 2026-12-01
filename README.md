<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img alt="SHARE Implementation — Reference Scoring Pipeline and Validation Suite" src="assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ConductScience-Foundation/share-implementation/actions/workflows/ci.yml">
    <img alt="CI Status" src="https://github.com/ConductScience-Foundation/share-implementation/actions/workflows/ci.yml/badge.svg">
  </a>
  <img alt="Version 0.5.0" src="https://img.shields.io/badge/version-0.5.0-1E42A8?labelColor=0F172A">
  <img alt="Result Contract 1.0.0" src="https://img.shields.io/badge/result%20contract-1.0.0-059669?labelColor=0F172A">
  <img alt="Tests 229 Passing" src="https://img.shields.io/badge/tests-229%20passing-15803D?labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0F172A?labelColor=0F172A">
</p>

# SHARE Implementation

> **Reference scoring pipeline, repository-native adapters, resumable hash-sharded CSV runners, and reproducibility validation suite for the SHARE Framework.** `229` automated verification tests, SHA-256 contract pinning, and exact coverage reconciliation across `76.4M+` records.

Built by **[Shuhan He](https://github.com/ShuhanCS)** (`https://github.com/ShuhanCS`), Yijian Henry He, and Louise Corscadden with **[ConductScience](https://conductscience.com)** (`https://conductscience.com`), published through **[ConductScience Foundation](https://github.com/ConductScience-Foundation)** (`https://conductsciencefoundation.org`). Live platform: **https://sharescore.org**.

<p align="center">
  <sub>ATTRIBUTED TO &amp; SUPPORTED BY</sub>
  <br/><br/>
  <a href="https://conductscience.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/cs-badge-dark.svg">
      <img alt="ConductScience" src="assets/cs-badge-light.svg" height="38" align="middle">
    </picture>
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/ShuhanCS">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/shuhancs-badge-dark.svg">
      <img alt="Shuhan He (@ShuhanCS)" src="assets/shuhancs-badge-light.svg" height="38" align="middle">
    </picture>
  </a>
</p>

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-architecture-light.svg">
    <img alt="SHARE Implementation Streaming Scoring and Reconciliation Pipeline" src="assets/pipeline-architecture-light.svg" width="100%">
  </picture>
</p>

---

Reference scoring code and reproducibility artifacts for the SHARE framework.

- Component version: `0.5.0`
- Result contract: `1.0.0`
- Candidate rubric: `2.0.0-beta.1`
- Candidate status: validated candidate, not adopted, not live

This repository now keeps four paths deliberately separate:

1. `scoring/share2_candidate.py` is the opt-in aggregator for the exact SHARE `2.0.0-beta.1` contract. It scores caller-supplied terminal signal decisions and does not claim to derive them from repository records.
2. `scoring/normalized_production_snapshot.py` is the conservative adapter for
   the restored, flattened ShareScore `records` table. It awards only signals
   the pinned repository policy can still prove.
3. `scoring/tier1_score.py` is the repository-native rich re-harvest scorer
   used to compose ShareScore score release `0.3.0` over the frozen production
   universe. It is separate from the normalized adapter.
4. `scoring/rescore_unified.py` is the historical inline-mapping prototype. Its filenames and numerical artifacts are preserved for reproducibility, but it is not the SHARE 2.0 candidate scorer.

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

## Rich re-harvest release adapter

Component `0.5.0` adds the native Tier-1 scoring path used by ShareScore score
release `0.3.0`. Eligibility remains the exact 76,402,788-record production
universe; richer or larger repository harvests supply evidence but never add
eligible records. Every output stays keyed by exact production `records.id`
and retains the repository-specific native `source_record_key`.

The release identities are frozen in three contracts:

| Contract | Version | SHA-256 |
| --- | --- | --- |
| Rich source schema | `1.0.0` | `a1ad33fbe4f6e87c18fb408dc3f800250168c09fac392a85280844eb92af955f` |
| Rich scoring policies | `1.0.0` | `f81bfd723ec769aa52054d7df30df84e3d9412dec1326ecd60b59bdad8578e72` |
| Rich source and join audit | `1.0.0` | `5138df7fd94c124b34de37c67c4caf8f181b6aecc6d9c99d55c4693ce3e97bd6` |

The final production LEFT JOIN has this terminal disposition:

| Disposition | Records |
| --- | ---: |
| Scored from matched rich evidence | 76,401,346 |
| Unsupported because no repository policy exists | 64 |
| Unsupported because the exact native key is absent from the rich harvest | 1,378 |
| Not evaluable | 0 |
| Failed | 0 |
| Total | 76,402,788 |

The 1,378 absent-native-key records are explicit tombstones: they receive
score zero, backend status `2` (`unsupported`), and zero supported, evaluable,
passed, source-missing, and failed masks. This preserves coverage without
inventing evidence or describing an evaluation that never occurred. The exact
distribution is SRA 782, ClinicalTrials.gov 8, GEO 43, Dryad 60, NASA 186,
and OpenNeuro 299. Figshare's 63 records and OSF's one record are the 64
repository-level unsupported rows.

Repository mappings stay fixed-denominator and provenance-aware. OpenAIRE,
Zenodo, and EDI use audited source-specific state builders; SRA,
ClinicalTrials.gov, GEO, Dryad, NASA, and OpenNeuro use the canonical rich
presence projection. R1-R5 remain unsupported in this release. Outcomes are
reportable but never scored.

The implementation entry points are:

- `scoring/tier1_score.py`: rich source rows to canonical terminal states and
  backend-compatible score rows;
- `scoring/tier1_emit_modela.py`: production-ID join and deterministic shard
  emission;
- `scoring/tier1_validate.py`: mask, score, digest, partition, and result-
  contract validation; and
- `scoring/tier1_compose.py`: audited coverage composition.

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
  rich-reharvest-snapshot-1.0.0.json # Native release projection schema
  rich-reharvest-policies-1.0.0.json # Native repository scoring rules
  rich-reharvest-source-audit-1.0.0.json # Frozen universe and join disposition
  openaire-open-mapping-registry-1.0.0.json # Exact audited OpenAIRE aliases
  share-pledge-mapping-receipt-1.0.0.json # Frozen pledge parity projection
scoring/
  result_contract.py              # Canonical input/result semantics
  share2_candidate.py             # Opt-in terminal-state aggregation
  normalized_production_snapshot.py # Conservative record adapter and masks
  score_production_snapshot.py      # Streaming backend CSV shard runner
  shard_production_snapshot.py      # raw psql JSONL to bounded hash shards
  tier1_score.py                    # Native rich-reharvest state builders
  tier1_emit_modela.py              # Production-ID join and shard emission
  tier1_validate.py                 # Native artifact integrity validation
  tier1_compose.py                  # Native coverage composition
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


---

## Attribution & Ecosystem Links

- **Repository:** https://github.com/ConductScience-Foundation/share-implementation
- **SHARE Framework (Python scorer):** https://github.com/ConductScience-Foundation/share-framework
- **SHARE Pledge Registry (11 repositories):** https://github.com/ConductScience-Foundation/share-pledges
- **ShareScore Live Platform:** https://sharescore.org
- **ShareScore API Documentation:** https://api.sharescore.org/docs
- **ConductScience:** https://conductscience.com
- **ConductScience Open Research:** https://conductscience.org
- **ConductScience Foundation:** https://conductsciencefoundation.org
- **Principal Author (Shuhan He):** https://github.com/ShuhanCS (ORCID: https://orcid.org/0000-0002-9902-5077)
- **Citation Metadata:** See [CITATION.cff](CITATION.cff)
