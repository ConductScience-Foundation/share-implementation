# Agent 8 — OSF harvest + concept-mapped pledge

_Coordinator brief, 2026-07-17. Flips OSF from `unsupported (0/25)` to scored
using the medium-broad interpretability map. Sibling of Agent 7 (Figshare)._

## Read first
`docs/plans/tier1/share2-interpretability-map.md` — the pledge equivalence spec.
Map OSF's real fields to signal **concepts**. An OSF wiki that documents methods
satisfies H1; a `docs` component satisfies R1. That is a pledge, not
over-claiming. Record an evidence pointer for every True so the community can verify.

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
repo-wide defaults — they need real per-record depositor evidence.

## The scorer is an aggregator — emit per-record decisions
EDI-style snapshot: one row per record, one 0/1 column per signal you can speak
to. `1` = `present` (approved evidence form observed), `0` = `absent` (source
inspected, none found), column omitted = OSF cannot express the concept →
`unsupported`. Capture `source_missing`/`not_evaluable`/`failed` in the receipt.

## Scope — full corpus via the fleet (production subset + expansion)
**Production subset — scores NOW (frozen universe):** the OSF records already in
production. Extract keys:
```
duckdb: SELECT record_id, doi, native_accession
FROM read_csv('C:\Users\Shuha\projects\misc\share2-tier1\handoff\sharescore-production-record-crosswalk-1.0.0.csv.zst',
              columns={'record_id':'VARCHAR','repository':'VARCHAR','doi':'VARCHAR','native_accession':'VARCHAR'},
              auto_detect=false, null_padding=true)
WHERE repository = 'OSF'
```
  Flag it `in_production=true`; scores under the frozen
  `eligible_record_count = 76,402,788` (UNCHANGED) and flips OSF off 0/25.

**Full corpus — scores in an EXPANSION release:**
Harvest the full SHARE-relevant OSF corpus: **public nodes with files,
registrations, and preprints** — the data-bearing objects. Skip empty/personal
nodes with no files and no metadata (they dominate node count and add no SHARE
value). Everything beyond the ~1 production record stages into the SAME
`snapshots\osf.db`, labeled `in_production=false`, for a universe-expansion
release that GROWS eligible_record_count. Never touch the frozen count.

## Source — OSF API v2 (public objects; JSON:API, paginated)
- Node: `GET https://api.osf.io/v2/nodes/{guid}/`
- Registrations: `GET https://api.osf.io/v2/registrations/{guid}/`
- Preprints: `GET https://api.osf.io/v2/preprints/{guid}/`
- Contributors: `GET https://api.osf.io/v2/nodes/{guid}/contributors/`
- Identifiers (DOI): `GET https://api.osf.io/v2/nodes/{guid}/identifiers/`
- License: `GET https://api.osf.io/v2/nodes/{guid}/license/`
- Institutions: `GET https://api.osf.io/v2/nodes/{guid}/institutions/`
- Files: `GET https://api.osf.io/v2/nodes/{guid}/files/osfstorage/`
- Wiki: `GET https://api.osf.io/v2/nodes/{guid}/wikis/`
- Linked nodes: `GET https://api.osf.io/v2/nodes/{guid}/linked_nodes/`
- Respect pagination and rate limits; back off on HTTP 429.

## Fields to pull (then map via the interpretability map)
`title`, `description`, `category`, `tags[]`, contributors (with ORCID in
`social`, and `bibliographic`/`permission` roles), `node_license`
(name/permissions), `date_created`/`date_modified`, `public`, DOI from
identifiers, `affiliated_institutions`, wiki pages, linked/related nodes,
registration metadata (methods, ethics), and files (name). Pledge True on any
evidence form in the map's equivalence class for each signal.

R1–R5 come from file names (and wiki/docs components) — capture them; they feed
0.4.x. Honor the map's broad R equivalence classes (an OSF wiki counts for R1).

## Deliverables (drop root `C:\Users\Shuha\projects\misc\share2-tier1\`)
1. `snapshots\osf.db` — table `share_evidence`: `native_id` (GUID), `doi`
   (normalized, if minted), then one 0/1 column per supported signal. Plus
   `snapshots\osf.db.sha256`.
2. `registry\osf.pledge.json` — per record, an **evidence receipt** for every
   `present` signal: `form_id`, `source_uri`, `locator`/filename, `observed_at`
   (timestamp passed in), `mapping_version` = `1.0.0`, optional `content_hash`;
   plus any `source_missing`/`not_evaluable`/`failed` states.
3. `registry\osf.files.json` — `{guid: [filenames]}` for R (0.4.x).
4. `registry\osf.source.json` — api_base, harvest timestamp (passed in),
   record_count, phase1_prod_matched of ~1, snapshot_sha256.
5. `audit\osf.provenance.json` — per emitted signal distribution; uniform
   columns FLAGGED for community review (not auto-dropped) unless the uniform
   value is a defaulted field with no real evidence. List omitted signals + reason.

Exact label everywhere: **`OSF`** (matches crosswalk `repository` and pledge
`repo_label`).

## Validation before done
- The Phase-1 production record present (or documented miss).
- Every True has an evidence pointer.
- `supported_count` = emitted columns; state `ceiling = supported_count * 4`.
- File list captured.
- Idempotent.

## Fleet harvest — reuse Agent 5's 43-IP harness + tokens + embeds
Reuse Agent 5's proven 43-IP fleet (do NOT rebuild infra); swap endpoint +
mapper. OSF is the throttle-heavy repo, so THREE multipliers stack — all required
to make the full corpus tractable:
1. **Distinct IP per worker** — the 43 fleet IPs (7 Azure F* + 36 GCP G*).
2. **Distinct OSF personal-access token per worker** —
   `Authorization: Bearer <token>` raises the per-worker ceiling far above
   anonymous. Provision ~43 tokens (free OSF accounts); assign one per shard.
3. **Embeds to collapse ~6 calls into 1** — the key OSF speedup. JSON:API embeds
   related resources into the node call:
   `GET https://api.osf.io/v2/nodes/{guid}/?embed=contributors&embed=license&embed=identifiers&embed=affiliated_institutions`
   Fetch files/wiki only when the node actually has them. This turns each record
   from ~6 round-trips into ~1–2.

Fleet scheduling — **quota-constrained (updated 2026-07-17).** GCP is hard-maxed
(CPUS_ALL_REGIONS 32/32) and Azure eastus has ~3 free vCPUs; Zenodo holds the
rest. A fresh 43-IP GCP/Azure fleet WILL FAIL on quota. Split the work:
- **Production subset (~1) — RUN NOW, no fleet.** One API call; instant. Flips OSF
  off 0/25 for 0.4.0.
- **Full corpus — path with real headroom (run in PARALLEL with Figshare by using
  a DIFFERENT provider):**
  1. **Multi-provider fleet (fastest available):** build OSF's IPs on a provider
     with quota — Oracle Cloud Always-Free, AWS, Hetzner, DigitalOcean — separate
     from whatever Figshare uses, so both run at once. Add per-worker tokens.
  2. **Sequential reuse:** reuse Zenodo's freed 43 IPs after ~midnight (after
     Figshare, if sharing that fleet).
  3. **Quota increase:** GCP/Azure bumps as overflow (GCP can take 24–48h).
  Either way, OSF's throttle + size means the full corpus streams into Sat/Sun —
  fine, days of margin before Monday.

Design (same as Zenodo):
1. **Enumerate once:** page `GET https://api.osf.io/v2/nodes/` (and
   `/registrations/`, `/preprints/`), filtering to data-bearing objects →
   `work\osf.worklist.csv` (guid, type, doi if any). Single worker.
2. **Shard:** worker k of 43 processes rows where `sha256(guid) mod 43 == k`.
3. **Harvest per worker:** the embedded node call above, map via the
   interpretability map, append to `snapshots\osf.shard-<k>-of-43.db`, checkpoint
   every 200 objects to `work\osf.progress-<k>.json` (resumable).
4. **Backoff:** adaptive on HTTP 429; OSF returns `Retry-After` — honor it.
5. **Merge (Coordinator):** union shard DBs → `snapshots\osf.db` (dedup by guid),
   concatenate per-shard pledge/files JSON.

The ~1 production record scores in the first minute regardless.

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
   and Azure near-full, so build OSF's fleet on a provider WITH headroom
   (Oracle/AWS/Hetzner/DigitalOcean) — ideally a DIFFERENT provider than Figshare
   so both run in parallel. Never spam failed create-calls at a maxed region.
   Ramp provisioning on whatever provider you use (items 1–5 still apply).

## Anti-throttle discipline — do NOT get banned (CRITICAL for OSF)
OSF bans faster than any other repo here. Every worker MUST:
1. **Authenticated token per worker** — anonymous OSF limits are punishing; a
   token per IP is both a speedup AND anti-throttle. Never run anonymous at scale.
2. **Probe before ramping.** Read OSF's rate headers; cap at **~70% of the
   observed per-token/per-IP limit** — never 100%.
3. **Per-worker token-bucket limiter** with ±20% jitter so the 43 workers never
   burst in sync.
4. **AIMD:** on any HTTP 429, back off exponentially AND **halve** the rate;
   recover slowly. OSF returns `Retry-After` — honor it exactly.
5. **Circuit breaker per IP/token:** on >5 consecutive 429/403, quarantine that
   worker 15 min, resume from checkpoint. Never hammer a throttling worker.
6. **Embeds reduce throttle pressure** — fewer calls per record = fewer chances
   to trip the limit. Use `embed=` (above), and only call files/wiki when present.
7. **Polite identity:** descriptive `User-Agent` + contact email.
8. **One IP + one token per worker, never shared.** Checkpoint every 200 objects
   so a quarantined/preempted worker resumes without re-fetching.
9. **Aggregate ceiling:** if OSF 429s fleet-wide, step the WHOLE fleet down — a
   fleet-wide ban is the one thing that actually blows the timeline.

## Handoff
Ping Coordinator. Coordinator updates `tier1-pledge-supported-sets.json` +
`pledges-v2\osf.pledge-v2.json` from `[]` to your real supported set and folds
OSF into the next release. Do NOT touch `eligible_record_count`.
