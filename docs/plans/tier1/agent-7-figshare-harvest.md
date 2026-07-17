# Agent 7 — Figshare harvest + concept-mapped pledge

_Coordinator brief, 2026-07-17. Flips Figshare from `unsupported (0/25)` to
scored using the medium-broad interpretability map. Sibling of Agent 8 (OSF)._

## Read first
`docs/plans/tier1/share2-interpretability-map.md` — the pledge equivalence spec.
You map Figshare's real fields to signal **concepts**, not canonical forms. A
Figshare field that *means the same thing* as the reference detector satisfies
the signal. That is a pledge, community-verifiable, NOT over-claiming.

## Version & receipts — map v1.0.0, release 0.4.0 (rubric 2.0.0-beta.2)
This harvest feeds the **0.4.0** compatibility-plus-R baseline under the broadened
rules — NOT frozen 0.3.0. Apply **interpretability map v1.0.0**. Do NOT stamp your
output with the beta.1 semantic hash; Coordinator assigns the new `2.0.0-beta.2`
contract when scoring. You emit decisions + receipts.

Per-signal terminal states (use these exact names): `present`, `absent`,
`source_missing`, `not_evaluable`, `unsupported`, `failed`.

**Depositor-agency guardrail (from the map):** repository *policy* can prove
repo-enforced properties, but repo *plumbing* cannot prove depositor-agency
signals. Do NOT credit A5 (format openness) or R3 (package manifest) from
repo-wide defaults — they need real per-record depositor evidence (an actual open
data file; an actual manifest file).

## The scorer is an aggregator — you emit per-record decisions
`scoring/share2_candidate.py` consumes decisions, not raw fields. Snapshot is
EDI-style: one row per record, one 0/1 column per signal you can speak to.
- `1` = `present` (an approved evidence form in the signal's equivalence class)
- `0` = `absent` (source fully inspected, no approved form found)
- column omitted = Figshare cannot express this concept → `unsupported`
- capture `source_missing` / `not_evaluable` / `failed` in the pledge receipt.

For every `present`, record an **evidence receipt** (see Deliverables) so the
community can verify.

## Scope — full corpus via the fleet (goal: today)
Harvest the full SHARE-relevant Figshare corpus. For SHARE that is **dataset-type
items** (Figshare `item_type=3`) plus dataset collections — NOT individual
figures/papers/posters, which are not datasets and would bloat the run without
SHARE value. Rough size ~1M dataset items.

One harvest, two outputs:
- **Production subset — scores NOW (frozen universe):** the ~63 records already
  in the crosswalk. Extract keys:
```
duckdb: SELECT record_id, doi, native_accession
FROM read_csv('C:\Users\Shuha\projects\misc\share2-tier1\handoff\sharescore-production-record-crosswalk-1.0.0.csv.zst',
              columns={'record_id':'VARCHAR','repository':'VARCHAR','doi':'VARCHAR','native_accession':'VARCHAR'},
              auto_detect=false, null_padding=true)
WHERE repository = 'Figshare'
```
  Flag these `in_production=true`; they score under the frozen
  `eligible_record_count = 76,402,788` (UNCHANGED) and flip Figshare off 0/25.
- **Full corpus — scores in an EXPANSION release:** every other dataset item
  stages into the SAME `snapshots\figshare.db`, labeled `in_production=false`,
  for a new universe release that GROWS eligible_record_count. Never mutate the
  frozen count; the expansion is a separate release line.

## Source — Figshare public API v2 (no auth for public articles)
- Full record: `GET https://api.figshare.com/v2/articles/{id}`
- Search by DOI: `POST https://api.figshare.com/v2/articles/search` with body `{"doi": "<doi>"}`
- List: `GET https://api.figshare.com/v2/articles` (paginated, page_size up to 1000)
- Back off on HTTP 429.

## Fields to pull (then map via the interpretability map)
`title`, `description`, `authors[]` (with `orcid_id`, `role`), `categories[]`,
`tags[]`, `license` (value/name/url), `doi`/`resource_doi`, `references[]`,
`funding`/`funding_list[]`, `is_public`/`status`, `is_embargoed`/`embargo_date`,
`version`, `timeline`, `custom_fields[]`, and `files[]` (name, size). Consult the
map's equivalence class for each signal; pledge True on any listed form.

R1–R5 come from `files[]` filenames — capture them (below); they feed 0.4.x.
Reuse detectors from `share2val.measure.zenodo_founding` as ONE accepted form,
but honor the map's broader R equivalence classes too.

## Deliverables (drop root `C:\Users\Shuha\projects\misc\share2-tier1\`)
1. `snapshots\figshare.db` — table `share_evidence`: `native_id` (article id),
   `doi` (normalized: strip leading `doi:`, lowercase), then one 0/1 column per
   supported signal. Plus `snapshots\figshare.db.sha256`.
2. `registry\figshare.pledge.json` — per record, an **evidence receipt** for
   every `present` signal: `form_id` (which equivalence-class form),
   `source_uri`, `locator`/filename, `observed_at` (timestamp passed in),
   `mapping_version` = `1.0.0`, optional `content_hash`; plus any
   `source_missing`/`not_evaluable`/`failed` states. Powers community verification.
3. `registry\figshare.files.json` — `{doi: [filenames]}` for R (0.4.x).
4. `registry\figshare.source.json` — api_base, harvest timestamp (passed in),
   record_count, phase1_prod_matched of ~63, snapshot_sha256.
5. `audit\figshare.provenance.json` — per emitted signal: True/False/null
   distribution. Uniform columns are FLAGGED for community review, not
   auto-dropped (a repo where every record is genuinely CC-BY legitimately has
   A2 all True). Drop only if the uniform value reflects an importer default with
   no real per-record evidence. List omitted (unsupported) signals with reason.

Exact label everywhere: **`Figshare`** (matches crosswalk `repository` and the
pledge `repo_label`).

## Validation before done
- 100% of Phase-1 DOIs present (or a documented miss list).
- Every True has an evidence pointer in the pledge file.
- `supported_count` = emitted columns; state `ceiling = supported_count * 4`.
- File lists captured for Phase-1 records.
- Idempotent: same input yields identical snapshot bytes.

## Fleet harvest — reuse Agent 5's 43-IP harness (goal: done today)
Do NOT build new fleet infra. Agent 5 already runs a proven 43-IP REST fleet
(7 Azure F* + 36 GCP G*) with worklist-sharding, resumable shard blobs, 20-min
staging, 15-min monitor, and teardown. Reuse it verbatim — swap only (a) the
endpoint and (b) the record→signal mapper. Coordinate with Agent 5 for the harness.

Fleet scheduling — **quota-constrained (updated 2026-07-17).** GCP is hard-maxed
(CPUS_ALL_REGIONS 32/32, zero headroom) and Azure eastus has ~3 free vCPUs —
Zenodo's running fleet holds the rest. A fresh 43-IP GCP/Azure fleet WILL FAIL on
quota; do not try. Split the work:
- **Production subset (~63) — RUN NOW, no fleet.** ~63 API calls; run locally (or
  on 1 free Azure VM) in under a minute. Flips Figshare off 0/25 for 0.4.0.
- **Full corpus — pick a path with real headroom:**
  1. **Multi-provider fleet (fastest available):** build the 43 IPs on providers
     WITH quota — Oracle Cloud Always-Free, AWS, Hetzner, DigitalOcean — instead
     of forcing GCP/Azure. Parallel today.
  2. **Sequential reuse:** when Zenodo finishes (~midnight) and its fleet tears
     down, reuse those freed 43 IPs. No new quota; Figshare done ~Sat AM.
  3. **Quota increase:** request GCP CPUS_ALL_REGIONS + Azure family bumps now, as
     OVERFLOW — GCP all-regions increases can take 24–48h, so not the critical path.
  Recommended: production subset now, then full corpus via (1) if other-provider
  accounts exist, else (2).

Harvest design (same as Zenodo):
1. **Enumerate once:** page `GET https://api.figshare.com/v2/articles?item_type=3`
   (page_size 1000) → `work\figshare.worklist.csv` (native_id, doi). Single worker.
2. **Shard:** worker k of 43 processes rows where `sha256(native_id) mod 43 == k`.
3. **Harvest per worker:** `GET https://api.figshare.com/v2/articles/{id}`, map via
   the interpretability map, append to `snapshots\figshare.shard-<k>-of-43.db`,
   checkpoint every 500 records to `work\figshare.progress-<k>.json` (resumable).
4. **Backoff:** adaptive on HTTP 429; target ~80% of the observed per-IP limit.
5. **Merge (Coordinator):** union shard DBs → `snapshots\figshare.db` (dedup by
   native_id), concatenate per-shard pledge/files JSON.

ETA: full dataset corpus done **this evening** on the dedicated fresh fleet. The
~63 production records finish in the FIRST minute regardless — they never wait on
the corpus.

## Cloud provisioning safety — do NOT get your Azure/GCP account flagged
Sudden mass VM provisioning across many IPs/regions is the classic auto-flag
signature (reads as mining/botnet), worst on newer accounts. Every fleet MUST:
1. **Ramp, don't burst.** Bring VMs up in staggered batches over several minutes
   (e.g., 5–8 at a time), NOT all 43 in one call — a vertical spike is the flag.
2. **Established billing accounts only** — reuse the accounts Agent 5's Zenodo
   fleet already ran on (proven to tolerate 43 IPs). Never a fresh trial/free-tier
   account for a 43-VM job.
3. **Concentrate regions.** A few established regions, not 43 exotic ones —
   cross-region sprawl is itself a flag.
4. **Spot/preemptible instances** — resumable harvest tolerates preemption, and
   it's a lower-profile footprint.
5. **Answer any cloud verification email immediately** — ignoring a "confirm your
   usage" check turns into an account hold.
6. **Don't force fleets onto maxed quota** (see Fleet scheduling): GCP is 32/32
   and Azure near-full, so build the full-corpus fleet on providers WITH headroom
   (Oracle/AWS/Hetzner/DigitalOcean) or reuse the freed Zenodo fleet. Never spam
   failed create-calls at a maxed region — that itself reads as abuse. Ramp
   provisioning on whatever provider you do use (items 1–5 still apply).

## Anti-throttle discipline — do NOT get banned
A banned IP costs more time than going slower. Every worker MUST:
1. **Probe before ramping.** Read the rate-limit headers on first responses
   (Figshare returns `X-RateLimit-Limit` / remaining) and cap the worker at
   **~70% of the observed per-IP limit** — never 100%.
2. **Per-IP token-bucket limiter** (not naive sleep), with ±20% jitter between
   requests so the 43 workers never burst in sync.
3. **AIMD:** on any HTTP 429, back off exponentially AND **halve** the worker's
   rate; recover by slow additive increase. Honor `Retry-After` exactly.
4. **Circuit breaker per IP:** on >5 consecutive 429/403, quarantine that IP
   10–15 min, then resume from its checkpoint. Never hammer a throttling IP.
5. **Polite identity:** descriptive `User-Agent` with a contact email — anonymous
   clients get throttled/banned far harder.
6. **One IP per worker, never shared.** Checkpoint every batch so a paused or
   preempted worker resumes without re-fetching (retries trip limits).
7. **Aggregate ceiling:** if Figshare starts 429-ing fleet-wide, step the WHOLE
   fleet down — don't push through.

Figshare-specific: the `item_type=3` filter cuts total calls; polite UA + the
70% cap is what keeps a well-behaved fleet un-banned at Figshare's limits.

## Handoff
Ping Coordinator. Coordinator updates `tier1-pledge-supported-sets.json` +
`pledges-v2\figshare.pledge-v2.json` from `[]` to your real supported set and
folds Figshare into the next release. Do NOT touch `eligible_record_count`.
