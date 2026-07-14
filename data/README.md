# Historical Prototype Data

This directory documents external inputs used by the historical inline-mapping prototype in `scoring/rescore_unified.py`. These inputs do not constitute SHARE `2.0.0-beta.1` repository adapters, and they are not used by `scoring/share2_candidate.py`.

The candidate scorer accepts explicit tri-state decisions for the exact 25 manifest signals. It does not infer those decisions from the flattened data sources below.

## Historical DuckDB inputs

| File | Source URL | Historical record count | Build method |
|---|---|---:|---|
| `zenodo_tiered_full.db` | https://zenodo.org/api/records | 1.3M | Paginate dataset records and store them in DuckDB |
| `dryad.db` | https://datadryad.org/api/v2/datasets | 109K | Paginate the datasets endpoint |
| `openaire.db` | https://api.openaire.eu/search/datasets | 73.4M | Harvest via OAI-PMH or graph dumps |
| `openneuro_full.db` | https://openneuro.org/crn/graphql | 1,873 | Query datasets through GraphQL |
| `sra_full.db` | https://console.cloud.google.com/bigquery?p=nih-sra-datastore&d=sra | 644K | Query `nih-sra-datastore.sra.metadata` |
| `nasa.db` | https://data.nasa.gov/api/3/action/package_search | 27K | Paginate `package_search` |
| `edi.db` | https://pasta.lternet.edu/package/eml | 47K | Crawl EML documents |

Counts describe historical snapshots and are not freshness claims.

## Historical JSON batches

ClinicalTrials.gov and GEO inputs were stored as JSON batches:

```text
clinicaltrials_bulk/batches/*.json
geo_bulk/batches/*.json
```

## Environment variable

Point the legacy scripts at the directory containing those external files:

```bash
export SHARE_DATA_DIR=/path/to/share-implementation/data
```

## Historical validation artifacts

| File | Description |
|---|---|
| `derivative_analysis_dataset.csv` | Historical Zenodo records with derivative flags |
| `validation_v2.json` | Historical pre-computed validation statistics |

The `v2` filename is retained for compatibility; it is not evidence that the artifact implements SHARE `2.0.0-beta.1`.

## Public API boundary

The live API documents the public scoring system, not this non-adopted candidate:

- https://api.sharescore.org/docs
- https://api.sharescore.org/records?limit=100&sortBy=shareScore&sortOrder=desc
- https://api.sharescore.org/metrics/live

Do not compare candidate aggregation output with live API scores as if they shared a rubric version.
