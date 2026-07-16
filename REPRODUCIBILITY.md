# Reproducing SHARE Implementation Results

This repository contains four reproducibility paths with different meanings:

1. the opt-in SHARE `2.0.0-beta.1` candidate aggregator, which is deterministic and works from explicit signal decisions; and
2. the pinned normalized-production adapter and streaming CSV shard runner;
3. the pinned native rich-reharvest adapter and production-universe join; and
4. the historical methodology prototype, which depends on external repository snapshots and inline mappings.

The candidate is validated but not adopted and not live. Reproducing it does not reproduce the current public score at https://sharescore.org/.

## Prerequisites

- Python 3.9 or later
- the dependencies in `requirements-dev.txt`

```bash
python -m pip install -r requirements-dev.txt
```

The repository does not install `share-framework` from PyPI. The framework specification is maintained at https://github.com/ConductScience-Foundation/share-framework.

## Candidate contract integrity

The exact input contract is vendored at `contracts/share-rubric-2.0.0-beta.1.json`. This file is the newly authored canonical machine-readable rendering of the frozen SHARE 2 candidate contract and validation evidence. It is not a copy of a manifest that existed at the evidence commit.

The frozen evidence and receipts are maintained on this source branch:

https://github.com/ShuhanCS/sharescore/tree/codex/share2-founding-validation

The `candidate_head` recorded in the manifest identifies the frozen evidence state used to author the rendering; it is not the Git origin of a pre-existing manifest blob.

The vendored file's SHA-256 is:

```text
18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b
```

The manifest also pins two contract-level fingerprints:

```text
evaluation_signal_id_sha256 = 2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012
semantic_contract_sha256     = f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8
```

On PowerShell, verify the vendored file bytes with:

```powershell
(Get-FileHash contracts/share-rubric-2.0.0-beta.1.json -Algorithm SHA256).Hash.ToLowerInvariant()
```

The candidate scorer fails closed if the pinned version, status, 25 signal IDs, denominator, points, outcomes, or contract state move unexpectedly.

## Reproduce candidate aggregation

Prepare a flat JSON object mapping candidate signal IDs to booleans, `null`, or
explicit terminal-state strings. `true` means `present`, `false` means
`absent`, explicit `null` means `not_evaluable`, and an omitted signal means
`source_missing`. The other explicit states are `unsupported` and `failed`.

```json
{
  "S1": true,
  "S2": false,
  "R1": true,
  "R2": null,
  "E3": true
}
```

Run the opt-in scorer:

```bash
python -m scoring.share2_candidate decisions.json
```

The result uses a fixed denominator of 25 and awards four points per present
signal. For the example above, the score is 12.0. Every non-present terminal
state earns zero without shrinking the denominator. Views, downloads,
citations, derivatives, and mentions may be supplied through the strict
per-record envelope or their documented flat count aliases; they are normalized
under `reported_unscored` and never enter score math.

The canonical result schema is
`contracts/share-score-result-1.0.0.json`, with SHA-256
`15511852313787f6015fecdcc2a009353d9ce4015cb794d3b631595367a78b3e`.
Each result records producer and rubric identity, all 25 terminal states,
evidence receipts, fixed score math, per-bucket state counts, record identity,
and normalized outcomes. The runtime validator recomputes state counts, bucket
totals, and the final score and rejects unknown fields.

This step reproduces aggregation only. Repository-record decisions are handled
by the separately pinned normalized-production and rich-reharvest adapters
below.

## Reproduce rich re-harvest identities

Verify the exact native source, policy, and audit contracts:

```text
rich-reharvest-snapshot-1.0.0.json = a1ad33fbe4f6e87c18fb408dc3f800250168c09fac392a85280844eb92af955f
rich-reharvest-policies-1.0.0.json = f81bfd723ec769aa52054d7df30df84e3d9412dec1326ecd60b59bdad8578e72
rich-reharvest-source-audit-1.0.0.json = 5138df7fd94c124b34de37c67c4caf8f181b6aecc6d9c99d55c4693ce3e97bd6
```

The production crosswalk freezes 76,402,788 exact `records.id` values. The
release join retains all of them: 76,401,346 matched records are scored, 64
Figshare/OSF records are repository-level unsupported, and 1,378 production
native keys absent from the corresponding rich harvest are unsupported
tombstones. The tombstones have status 2 and all signal masks zero. Final
`not_evaluable` and `failed` counts are both zero.

Run the native contract and scorer-parity checks with:

```bash
python -m pytest -q tests/test_rich_reharvest_contracts.py
```

The test freezes all 11 repository counts, complete signal partitions,
support ceilings, source-key audit roots, terminal totals, and the tombstone
row primitive used by the release emitter.

## Reproduce normalized production adaptation

Verify the exact source and policy artifacts:

```text
normalized-production-snapshot-1.0.0.json = 59a0c98aea60bc819bc1e161a5ac6382b11fe208ae84b64ef2e80813796e98e6
normalized-production-source-audit-1.0.0.json = f736cffe465f8f9a558b4cfde08ebee7b8bcc69c8617a446a7a547fa03452659
normalized-production-policies-1.0.0.json = 6c9f5ceb5c02bbf71b91ac888f902369265beaa420b014f06e4270ac9eaba2fa
share-pledge-mapping-receipt-1.0.0.json = 5f5d759342b3b7d3b5a390aaabc3b714a84e077660961a558425b9f9dea246dc
openaire-open-mapping-registry-1.0.0.json = e3eaae114b03d5235734c2b30facc4ca417949b5f1dce59f8b7d4a36e79da348
adapter identity = f9f2e23b6f98f5b782421756002fa3ecb8f3d9e3c7b2a40357d8ba4226f07604
scorer identity = a237b3b5d76d709e009adbbcf0f845bff5f82f74687cf4ebbe43fb4643105ca7
```

The receipt freezes the exact supported, not-evaluable, and unsupported
partition plus the versioned rule IDs and pledge mapping digest for every
repository. Its 45 pledge-level `not_evaluable` mappings remain terminal
zero-point decisions; support ceilings count executable rules only.

OpenAIRE adapter `1.1.0` additionally pins a normalized-exact-only registry.
It contains 34 approved license source strings representing 740,112 observed
records. One 57-record Creative Commons URL string already matched adapter
`1.0.0`, leaving 740,055 newly recognized license records; the `embargo`
access alias rescues another 885, for a projected net uplift of 740,940.
Matching case-folds and collapses whitespace but preserves punctuation and URL
query/fragment bytes. The registry is consulted only for OpenAIRE. Its
explicit exclusion list keeps PDM, In Copyright, HAL copyright,
public-domain-mark, and other governance-decision values not evaluable.

The source audit pins the exact 76,402,788-row numeric preflight: zero negative
values in citation, view, download, and impulse outcomes; zero non-finite
values in influence and every legacy score float; and 58 negative ages.
`age`, outcomes, and legacy scores remain unscored, and signed ages are valid.

The production export must be raw JSON Lines from `psql -X -qAt`, projected as
`row_to_json(r)::text`, with `PGCLIENTENCODING=UTF8`, pager disabled, and rows
ordered by `r.id COLLATE "C" ASC`. Direct `COPY ... TO STDOUT` text is forbidden
because COPY text escaping doubles JSON backslashes and changes decoded source
values. `id` and `repository` are required; DOI, publication date, title, and
keywords may be null. Database `id` is both the backend record ID and source
record key.

```bash
set -o pipefail
export PGCLIENTENCODING=UTF8

psql "$DATABASE_URL" -X -qAt -P pager=off -v ON_ERROR_STOP=1 \
  --command "SELECT row_to_json(r)::text FROM records AS r WHERE r.repository = 'openaire' ORDER BY r.id COLLATE \"C\" ASC" |
python -m scoring.shard_production_snapshot \
  --output-dir openaire-source-shards \
  --manifest openaire-source-shards.manifest.json \
  --repository openaire --shard-count 1024 \
  --expected-count <canonical-repository-count> \
  --source-snapshot-ref <snapshot-ref> \
  --source-manifest-uri <canonical-source-manifest-uri> \
  --source-manifest-sha256 <64-hex-digest>
```

Run `python -m scoring.shard_production_snapshot --help` and pipe the global
stream through it under `set -o pipefail`. The splitter uses the versioned
`sha256-record-id-mod-v1` rule to produce bounded JSONL files without buffering
the corpus and compares IDs in exact UTF-8 byte order. Manifest contract
`1.0.1` binds the canonical source-snapshot manifest URI/hash and pins the
exact raw input and every output shard's ID, row count, byte count, and SHA-256
checksum. `--expected-count` is mandatory; expected, input, and output counts
must all match before any final shard or manifest is published. This makes an
early upstream `psql` EOF fail closed even before shell pipe failure is handled.

Run `python -m scoring.score_production_snapshot --help` for the complete shard
interface. Every invocation requires source and eligibility manifest hashes,
SemVer pledge identity, run/shard identity, partition algorithm, exact expected
count, and an output manifest path. A shard is not published unless row count,
terminal coverage, strict ordering, partition membership, and checksums
reconcile. OpenAIRE must be split into bounded shards before scoring.

The exact bulk artifact format is UTF-8 RFC4180 CSV with LF separators and a
required `record-scores-csv-v1` header. Signal bit order is S1-S5, H1-H5,
A1-A5, R1-R5, E1-E5. The runner emits `supported_mask`, `evaluable_mask`,
`passed_mask`, `source_missing_mask`, and `failed_mask`, then calculates the
same canonical `share2-record-score-v1` digest used by the backend loader.
Pledge-level not-evaluable signals set supported bits without evaluable bits.
On failed rows, only executable-rule bits are failed.

Canonical evidence JSONL is optional and bounded to at most 10,000 canary rows.
The full run reconstructs terminal states from the masks and pinned
policy/pledge identities without the storage and I/O cost of a 76-million-row
evidence sidecar.

Run the deterministic local performance check with:

```bash
python -m benchmarks.benchmark_normalized_production --records 10000
```

The 2026-07-14 Windows/Python 3.12.10 baseline measured 246.83 canonical API
records/second and 2,838.29 complete JSONL-to-CSV records/second. The complete
path includes source hashing, parsing, scoring, CSV serialization, durable
flushes, and manifest reconciliation; it excludes synthetic input generation
and the guarded psql export.

## Run parity and regression checks

```bash
python -m pytest -q
```

The offline suite verifies:

- byte parity with the pinned manifest;
- the exact signal identifiers and fixed `/25` arithmetic;
- every terminal state, fixed-denominator behavior, and cross-repository golden
  fixture semantics;
- evidence receipt normalization and canonical outcome-alias handling;
- rejection of detector IDs, unknown fields, malformed nested values, invalid
  outcome counts, conflicting aliases, and invalid terminal states;
- canonical-result tamper detection;
- deterministic output and contract-drift refusal;
- exact per-repository support ceilings and positive, negative, missing, and
  malformed production fixtures;
- backend mask, status, and digest parity; sorted CSV; dead-letter
  reconciliation; checkpoint resume; bounded evidence output; exact psql byte
  preservation; C-collation/UTF-8 ordering; truncated-stream refusal;
  deterministic sharding; and hash-partition enforcement; and
- preservation of the historical scorer's return shape.

## Historical methodology prototype

The following workflow reproduces historical development artifacts, not the SHARE 2.0 beta candidate. Its raw databases are intentionally not committed.

Set the directory containing those legacy DuckDB and JSON snapshots:

```bash
export SHARE_DATA_DIR=/path/to/share-implementation/data
```

Then run:

```bash
python scoring/rescore_unified.py
python validation/validate_v2.py
python validation/consistency_validation.py
```

See `data/README.md` for the expected historical inputs. The prototype contains inline mappings for seven repositories; it does not load mappings from https://github.com/ConductScience-Foundation/share-pledges and it does not implement the candidate's repository adapters.

Historical filenames such as `unified_scores_v2.json` and `results/validation_v2.json` are preserved for reference. The generic `v2` in those filenames is legacy naming and must not be read as SHARE `2.0.0-beta.1` parity.

## Reproducibility boundary

A production rescore requires the restored database export, source and
eligibility manifests, matching versioned pledges, and backend run/shard IDs.
Component `0.5.0` retains the deterministic flattened adapter and adds the
separate native rich-reharvest path. It does not claim those two evidence
models are interchangeable. Unsupported and missing states remain visible and
keep the fixed denominator of 25.
