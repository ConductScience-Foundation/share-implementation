# CCDI Data Catalog adapter plan

Plan version: `1.0.0`

## Goal

Produce reproducible SHARE 2 grades for every public CCDI Data Catalog record without changing the frozen global ShareScore release.

## Source

- Catalog search: `POST https://datacatalog.ccdi.cancer.gov/service/datasets/search`
- Data resources: `GET https://datacatalog.ccdi.cancer.gov/service/dataresources/all`
- Expected collection release `0.1.0`: 450 unique dataset records and 89 data resources.

## Work

1. Validate the response envelope, reported total, record identifiers, and data-resource identifiers.
2. Map five public catalog fields to approved SHARE `2.0.0-beta.2` evidence forms.
3. Emit 25 terminal signal states, score masks, evidence receipts, and record digests for every record.
4. Emit deterministic JSON Lines records plus collection and release receipts.
5. Reject a partial source population before an artifact is published.

## Boundary

The adapter reads public metadata only. It does not download patient-level or controlled files. It does not infer access, consent, license, or file evidence from an identifier or repository URL.

## Verification

```bash
python -m pytest -q tests/test_ccdi_catalog.py
```
