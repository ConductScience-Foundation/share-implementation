# SHARE 2.0 Foundation Evidence Release Specification

**Specification version:** 0.1.0  
**Status:** Proposed — planning only; no public artifacts are created by this specification.  
**Target release:** `evidence/share-2.0/0.1.0` in `share-implementation`  
**Primary audience:** independent researchers, repository partners, governance participants, and technical reviewers.

## 1. Purpose

Publish a clear, citable, and reproducible account of the SHARE 2.0 candidate
evaluation. A reader should be able to identify the exact rubric, inputs,
methods, results, limitations, and software needed to inspect the work without
needing access to the ShareScore product repository, internal presentation
materials, local machines, or production infrastructure.

This is a public scientific and technical record. It is not a deck archive,
operational runbook, or internal project history.

## 2. Repository roles

The Foundation repositories have distinct public responsibilities:

| Repository | Public responsibility | Evidence-release role |
| --- | --- | --- |
| `share-framework` | SHARE vocabulary, rubric contract, and governance-facing specification | Link to the released evidence index and retain the candidate's status. Do not copy data or analysis code here. |
| `share-implementation` | Reference implementation and reproducibility artifacts | **Canonical home** for the evidence release, code, aggregate results, receipts, and public data-access instructions. |
| `share-pledges` | Repository capability mappings | Retain only repository pledge and adapter-mapping material. Do not publish study results here. |

Canonical repository URLs:

- https://github.com/ConductScience-Foundation/share-framework
- https://github.com/ConductScience-Foundation/share-implementation
- https://github.com/ConductScience-Foundation/share-pledges

The source evidence currently lives in the ShareScore project, notably:

- https://github.com/ShuhanCS/sharescore/tree/deck/v0.38.0-consolidation/validation/share2
- https://github.com/ShuhanCS/sharescore/tree/deck/v0.38.0-consolidation/docs/validation
- https://github.com/ShuhanCS/sharescore/tree/deck/v0.38.0-consolidation/docs/deck/share2-pitch/v0.51.0

## 3. Public release boundary

### 3.1 Include

Publish material that lets an external reader understand and assess the work:

- a plain-language evidence index and citation information;
- the candidate rubric identity, fixed scoring rules, and version status;
- a methods report with cohort definitions, outcome definitions, exclusions,
  model specifications, statistical uncertainty, and scope;
- cleaned, tested analysis code that runs without product or production access;
- frozen, machine-readable configurations, input manifests, checksums, and run
  receipts;
- aggregate tables, figures, and result JSON/CSV files behind each published
  claim;
- a small synthetic or lawfully redistributable test fixture;
- transparent limitations and a statement that the association is
  observational, not causal.

### 3.2 Do not include

Do not copy source folders wholesale. Exclude:

- raw `.data/` corpora, raw EDI files, local downloads, database exports, and
  any data whose redistribution rights or privacy status are not confirmed;
- production host names, SSH aliases, credentials, internal paths, local user
  paths, deployment notes, operational incidents, and performance details;
- presenter scripts, deck source, judge or evaluator preparation, feedback
  logs, task handoffs, agent instructions, internal planning, or product
  strategy;
- unpublished exploratory work that has not been reviewed for methods,
  provenance, and wording;
- source records that expose personal data or repository terms that prohibit
  redistribution.

The release must not imply that restricted inputs are publicly downloadable or
that a result is independently rerunnable when only audit-level reproduction is
possible.

## 4. Proposed public package

```text
evidence/
  share-2.0/
    0.1.0/
      README.md                 # Central evidence index and reader guide
      METHODS.md                # Study design and statistical methods
      RESULTS.md                # Findings, boundaries, and interpretation
      LIMITATIONS.md            # Scope, missingness, and reproducibility limits
      CITATION.cff              # Citation metadata
      LICENSES.md               # Code/data/license boundaries
      CHANGELOG.md              # Evidence-release history
      inputs/
        manifest.json           # Source identity, dates, rows, checksums, access level
        sources.md              # Public acquisition and access instructions
      analysis/
        README.md               # Environment and execution order
        requirements.lock       # Pinned runtime environment
        scripts/                # Public, reviewed analysis scripts
      results/
        primary-result.json
        sensitivity-results.csv
        figures/
      receipts/
        preregistration.json
        run-receipt.json
        release-manifest.json
        checksums.sha256
      tests/
        fixtures/               # Synthetic or redistributable examples only
```

`README.md` is the sole entry point a reviewer needs. It must link to every
public method, result, and source manifest, and identify the release tag and
commit SHA used to make the package.

## 5. Source-to-release mapping

| Current material | Public treatment | Destination |
| --- | --- | --- |
| `validation/share2/share2val/`, validated scripts, and tests | Port only code that is safe to run without production access; add public run instructions and tests. | `analysis/scripts/`, `tests/` |
| `validation/share2/results/` | Publish reviewed aggregate outputs with provenance and release metadata. | `results/`, `receipts/` |
| `validation/share2/DATA.md` and `CHECKSUMS.sha256` | Rewrite as a public source and access manifest; remove local paths, machine details, and restricted-source instructions. | `inputs/manifest.json`, `inputs/sources.md` |
| `docs/validation/` preregistration and result reports | Consolidate into publication-ready methods, results, and limitations documents. Preserve original commit IDs and dates in receipts. | `METHODS.md`, `RESULTS.md`, `LIMITATIONS.md`, `receipts/` |
| Deck figures and dose-response JSON | Recreate only figures that are tied to a public result file, have a caption, and state the analysis boundary. | `results/figures/` |
| Raw source data and non-redistributable derived tables | Do not commit. Provide lawful acquisition instructions, cryptographic identifiers, and the exact availability status. | `inputs/sources.md` only |

## 6. Reproducibility levels

Every result must declare one of these statuses in both its receipt and reader
documentation:

| Status | Meaning | Required public material |
| --- | --- | --- |
| `fully_reproducible` | A reviewer can obtain the permitted inputs and execute the analysis end to end. | Code, environment, public inputs or acquisition script, manifest, checksums, tests, and result receipt. |
| `reproducible_with_access` | The method can be rerun when the reviewer obtains a stated restricted source. | Code, environment, manifest, access procedure, and expected aggregate outputs. |
| `auditable_only` | The raw input cannot currently be redistributed or rerun externally. | Detailed methods, aggregate output, input fingerprint, provenance, and an explicit explanation of the restriction. |

No result may use stronger language than its reproducibility status supports.

## 7. Public writing standard

Write for a scientist or repository partner asking: “What did you evaluate,
what did you find, and how can I check it?”

- Lead with the evidence and its practical meaning.
- Use stable technical language: cohort, outcome, estimate, confidence interval,
  source, and limitation.
- State positive findings precisely, for example, as a reported association in
  the stated cohort and not as proof of causation or universal performance.
- Keep candidate, adopted, and live status explicit and consistent with the
  Foundation contracts.
- Describe limitations directly but without internal process language or
  presentation-oriented framing.
- Do not mention internal reviewers, agents, deck revisions, local machines,
  production operations, or commercial strategy.

## 8. Release procedure

1. Select the exact ShareScore commits and analyses proposed for release.
2. Create a source inventory. Assign each file an owner, license/rights status,
   reproducibility status, published claim, and public disposition.
3. Independently review every result for provenance, methods, wording, and
   correspondence between its table/figure and machine-readable output.
4. Build the package under `evidence/share-2.0/0.1.0/`; do not import raw
   source trees.
5. Run automated tests and validate that every referenced checksum, path,
   source URL, version, and result value resolves.
6. Add a Foundation-facing overview link in `share-framework` after the
   implementation release is merged.
7. Tag the implementation repository release as `evidence-share-2.0-v0.1.0`
   and publish a GitHub release containing only the approved public package.
8. Record the release tag, commit SHA, package checksum, and any external data
   DOI in `receipts/release-manifest.json`.

The evidence package has its own semantic version. Publishing it does not by
itself change the `share-implementation` component version; a component version
bump is needed only if scoring behavior, contracts, or public runtime behavior
changes.

## 9. Acceptance criteria

A release is ready only when all of the following are true:

- The root evidence index identifies the exact candidate rubric, release
  version, scope, and status.
- Every public headline number links to a machine-readable result and method.
- Every input has a source, date or snapshot identity, row/record count where
  available, checksum, and reproducibility status.
- Every executable path runs from a clean environment and is covered by a
  documented test or expected-output check.
- No committed file contains credentials, personal local paths, production
  access information, internal process language, or unapproved raw data.
- The package contains no unsupported causal, cross-repository, adoption, or
  live-production claim.
- `share-framework` links to the final evidence index, while `share-pledges`
  remains limited to mappings.
- The release manifest and Git tag verify the published package bytes.

## 10. Non-goals

This release does not adopt SHARE 2.0, change the live ShareScore product,
replace a peer-reviewed methods paper, publish restricted raw data, or convert
internal presentation records into public documentation. It establishes a
clean, inspectable technical record from which future independent validation
and publication can proceed.
