# SHARE 2.0 Interpretability Map (medium-broad) — v1.0.0

_Coordinator, 2026-07-17. Restores the useful SHARE 1.0 mapping philosophy for
the SHARE 2 signal concepts. Repositories pledge that their real evidence
satisfies a signal concept and provide a verifiable evidence pointer. Concept
equivalence is the design — not over-claiming._

## Adopted release decision

The medium-broad rules below intentionally accept more than alternate spellings
of the frozen `2.0.0-beta.1` decisions. In particular, they broaden subject,
license, documentation, code, package-manifest, and packaging evidence. Because
the implementation changes both interpretation and executable rules, it MUST NOT
reuse the `2.0.0-beta.1` semantic hash.

- Rubric: `2.0.0-beta.2` with a newly computed semantic contract SHA-256.
- Interpretability map: `1.0.0`.
- `share-implementation`: `0.6.0`.
- Public score release: `0.4.0`, the one-time compatibility-plus-R baseline.
- Rich policy contract: `2.0.0`.
- Frozen parent: published `0.3.0` remains immutable and selectable.
- Eligibility: the same 76,402,788 production record IDs.
- Later releases: only `0.4.1+` use the monotonic incremental-R rules. The
  `0.4.0` baseline is allowed to change masks and status distribution because
  it changes the policy identity for all 25 signals.

The evaluation signal IDs and score math remain unchanged: 25 signals, five per
bucket, four points per present signal, fixed denominator 25. Views, downloads,
citations, derivatives, and mentions remain reported outcomes and never score.

## What “like SHARE 1.0” means

SHARE 1.0's prose, pledge files, and scorer used conflicting signal positions,
so literal ID-to-ID copying would corrupt results. Compatibility means restoring
its useful mechanism: repository-specific mappings may recognize any approved
native evidence form that proves the same concept. It does not restore 1.0's
truthiness bugs, value-weighted Access bucket, outcome-based R bucket, or proxy
fields that do not prove the concept.

## Why this exists
SHARE 1.0 scored Harmonization ~16.3 and Reuse ~19.6 because it mapped evidence
**by meaning**. 2.0-beta.1's reference detectors match narrow canonical forms
(e.g., only `README`), so real evidence expressed differently (`documentation.md`,
a codebook, a wiki) is scored as absent — a false negative. This map fixes that
by defining, per signal, a **medium-broad equivalence class**: any one of the
listed evidence forms satisfies the pledge.

## How a pledge works
1. A repo (or an agent harvesting it) inspects its records.
2. For each signal, if it observes **any** evidence form in that signal's
   equivalence class, it pledges the signal `True` for that record and **records
   which form it used** (the evidence pointer).
3. The evidence pointer is what makes community verification possible — a
   reviewer can see "R1 satisfied via `codebook.pdf`" and confirm or challenge.
   This is transparency that *enables* the pledge, not a gate that restricts it.
4. Equivalence classes are **versioned and extensible**: the community can add
   forms it agrees are semantically equivalent. A mapping expansion gets a new
   map and repository-mapping version; it never silently changes a historical
   score release.

Every positive evidence receipt records the equivalence `form_id`, source URI,
locator or filename, observation time, mapping version, and optional content
hash. One form can satisfy two signals only when it independently proves both
concepts. Repository policy can prove repository-enforced properties, but
repository plumbing cannot prove depositor-agency signals such as R3 or A5.

Terminal states are explicit:

- approved form observed: `present`;
- source completely inspected but no approved form observed: `absent`;
- expected source is unavailable or incomplete: `source_missing`;
- concept cannot be assessed for this record: `not_evaluable`;
- repository adapter cannot express the concept: `unsupported`;
- rule execution failed: `failed`.

"Medium-broad" = generous enough to count real evidence in any reasonable form,
bounded enough that *some* genuine evidence of the concept must exist. A signal
with no corresponding evidence in any form stays honestly unsupported/False —
and the community can dispute even that later.

## The map — 25 signals, equivalence classes

### S — Stewardship
- **S1 Geographic Context** — any of: geospatial bounding box / coordinates;
  named place, region, or country; spatial keyword; geographic coverage in the
  description or a custom field.
- **S2 Temporal Context** — any of: temporal coverage range; data-collection or
  study period; time-span stated in description or a custom field. (A bare
  publication date alone does not count; a stated collection period does.)
- **S3 Contributor Roles** — any of: CRediT roles; author/contributor role
  labels (PI, data collector, curator, maintainer); contributor-type distinction
  (author vs contributor); a named data steward/maintainer. A bare creator or
  author list does not count without a role or contributor distinction.
- **S4 Subject Classification** — any of: subjects; keywords; tags; categories;
  FOS/OECD codes; MeSH; discipline/topic field.
- **S5 Ethical Transparency** — any of: ethics/IRB statement; consent statement;
  data-use agreement; sensitive-data handling note; explicit "no ethics approval
  required" declaration.

### H — Harmonization
- **H1 Methods Documentation** — any of: methods section; protocol (inline or
  linked DOI); README/wiki containing procedures; methodology field; a data
  dictionary or codebook that actually documents generation or procedural
  methods. A documentation filename alone is R1, not H1.
- **H2 Contributor PID** — any of: ORCID; ISNI; or any recognized author
  identifier scheme.
- **H3 Organization PID** — any of: ROR; GRID; Ringgold; Crossref Funder ID;
  or any publicly resolvable institutional identifier on an affiliation. Plain
  affiliation text counts only after deterministic entity resolution to a PID.
- **H4 Bibliographic References** — any of: a references/citations list;
  related identifiers of type cites / isCitedBy / references; a bibliography.
- **H5 Description Quality** — a substantive, non-boilerplate abstract or
  description after markup normalization (at least 100 meaningful characters).

### A — Access
- **A1 Open Access Status** — any of: a public/open flag; an accessible data
  endpoint; an explicit open-access field; or an authoritative repository policy
  proving unrestricted access for this record. A landing page without accessible
  data does not count.
- **A2 License Clarity** — any of: SPDX identifier; recognized license name or
  URL; or an unambiguous rights statement that deterministically normalizes to a
  data license. Generic rights text or unspecified terms do not count.
- **A3 License Permissiveness** — any of: CC0, CC-BY, MIT, Apache, BSD,
  public-domain, or any OSI/CC-recognized open-reuse license. Restrictive,
  custom, no-license, NC, and ND terms do not count. A3 is evaluated separately
  from A2.
- **A4 No Embargo** — any of: not-embargoed flag; available now; embargo date
  absent or in the past.
- **A5 Format Openness** — at least one actual data file in an open or
  non-proprietary format (for example csv, tsv, txt, json, xml, nii, tif, wav,
  or fits), or a source-backed declared data format. PDF counts only when the
  research object itself is document data, not as a blanket open-data format.

### R — Reusability (from file lists; feeds 0.4.x)
- **R1 Documentation Artifact** — any of: README; `documentation.*`; a `docs/`
  folder; data dictionary; codebook; user guide; protocol file; project wiki.
- **R2 Analysis Code Shipped** — any of: a code file (.py, .R, .m, .ipynb, .do,
  .sas, .sh, .jl, .sql); a `scripts/`/`code/` folder; a linked code repository.
- **R3 Package Manifest** — any of: requirements.txt; environment.yml;
  Dockerfile; DESCRIPTION; package.json; renv.lock; setup.cfg/pyproject; a
  declared manifest.
- **R4 Transparent Packaging** — files are individually listed or an archive's
  members are browsable/extractable with visible contents; a single opaque,
  undocumented blob does not count.
- **R5 Meaningful Filenames** — at least one human-readable, descriptive
  filename with a basename of four or more characters; reject generic numbered
  names, hashes, UUIDs, and opaque accession-only strings.

### E — Engagement
- **E1 Related Publication** — any of: a linked article DOI; isSupplementTo /
  isReferencedBy a publication; a journal reference.
- **E2 Related Data** — any of: a linked dataset; related identifiers to other
  data; isDerivedFrom / isPartOf another dataset.
- **E3 Funding Information** — any of: funder name; grant/award number; a
  funding statement; a Funder ID.
- **E4 Version Tracking** — any of: a version field; a versioned DOI series; a
  revision history or changelog.
- **E5 Community Standard Compliance** — any of: declared or
  repository-enforced adherence to a domain standard (BIDS, MIAME/MINSEQE,
  CDISC, Darwin Core, DICOM, ISA-Tab, DataCite profile) or a source-backed
  standardized metadata profile. Generic schema.org `Dataset` typing alone does
  not prove community-standard compliance.

## Execution phases

- [x] Audit the authoritative SHARE 1 mechanism and identify historical ID
  drift, unsafe proxies, and rule conflicts.
- [x] Decide the rubric, map, component, policy, and score-release versions.
- [ ] Freeze the machine-readable `share2-interpretability-map-1.0.0` and
  `share-rubric-2.0.0-beta.2` contracts with canonical hashes.
- [ ] Replace ad-hoc Tier-1 builders with a portable versioned `anyOf` rule
  registry for all 25 signals, including independent A3/A4/A5 classifiers and
  locally owned R rules.
- [ ] Emit canonical per-signal evidence sidecars and retain their reference and
  hash through Model-A production re-keying and score-digest construction.
- [ ] Add positive and near-miss fixtures for every equivalence class, terminal
  state tests, policy/pledge parity, deterministic evidence, and full regression
  tests.
- [ ] Version and publish matching repository pledges/mappings.
- [ ] Generalize the rich 0.3-only validator/importer/finalizer for release
  `0.4.0`; the older normalized orchestrator is not the 0.4 publish path.
- [ ] Re-emit and reconcile all 76,402,788 production IDs, publish `0.4.0`, and
  run API plus eight-route browser QA.

## Governance after the baseline

The full-universe `0.4.0` rescore is an explicitly labeled one-time SHARE 2
compatibility baseline. Later mapping versions apply prospectively. Expansion-
driven recalculation uses the SHARE 1 ratchet (`max(current, recalculated)`),
while audited corrections, withdrawn evidence, and fraud remediation may lower a
later release under an explicit correction receipt. Rollback is always
republishing an immutable prior release.
