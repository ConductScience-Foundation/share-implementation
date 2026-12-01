"""Tier-1 compose engine (Agent 2, task 6).

Reads every registry/*.source.json receipt, scores each repo under frozen rubric
2.0.0-beta.1 using the Agent-6-audited evidence rules, and reconciles release
0.2.0 coverage: eligible = scored + unsupported + not_evaluable + failed.

Coverage semantics (matches backend share2-scoring.identity.ts):
  scored        = >=1 SUPPORTED signal is EVALUABLE (present, or reliably-observed
                  absent per Agent 6). A score of 0 with >=1 evaluable signal is
                  still 'scored' (an evidenced zero), NOT not_evaluable.
  not_evaluable = repo supports signals but this record has 0 evaluable signals.
  unsupported   = repo supports no signals (captured_signals empty).

R1-R5 are unsupported for all repos in 0.2.0 (decoupled to 0.3.0).
Read-only. Aggregates via DuckDB SQL; never materializes per-record rows here.
"""
import duckdb, json, os, glob

REG = os.environ.get("SHARE_TIER1_REGISTRY", os.path.join(os.environ.get("SHARE_TIER1_ROOT", "./share2-tier1"), "registry"))
R_SIGNALS = {"R1", "R2", "R3", "R4", "R5"}

# canonical share_evidence: signal -> column whose non-null presence = evaluable
CANON_COL = {
    "S1": "geographic", "S2": "temporal", "S3": "contributors", "S4": "subjects",
    "S5": "ethics", "H1": "methods", "H2": "contributor_orcid", "H3": "org_pid",
    "H4": "references", "H5": "description", "A1": "access_status", "A2": "license",
    "A3": "license", "A4": "access_status", "A5": "formats",
    "E1": "related_publication", "E2": "related_data", "E3": "funding",
    "E4": "version", "E5": "community_standard",
}

def evaluable_expr(col):
    return f'("{col}" IS NOT NULL)'

def score_openaire(path):
    c = duckdb.connect(path, read_only=True)
    n = c.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    # Agent-6 FINAL audit: H5 has_descriptions observed for ALL records
    # (P(present|false)=0 -> false=evaluable_absent) -> every record evaluable
    # -> scored. S4 has_subjects supported (false=evaluable_absent, don't credit
    # FOS). S3 has_contributors DROPPED (importer mismap: tracks authors not
    # contributors, 81% of TRUEs have no Graph contributor). S1/E4/R2 importer
    # defaults. A1/A2/A3 nullable = source_missing. A5 = real format content.
    evaluable_any = """(has_descriptions IS NOT NULL)"""  # H5 determinable for every record
    scored = c.execute(f"SELECT COUNT(*) FROM records WHERE {evaluable_any}").fetchone()[0]
    # positive-evidence (documentation-quality) view, for context only
    pos = """(has_descriptions OR has_subjects
      OR best_access_right_label IS NOT NULL
      OR (license IS NOT NULL AND license<>'')
      OR (formats IS NOT NULL AND formats<>'null' AND formats<>'[]'))"""
    pos_n = c.execute(f"SELECT COUNT(*) FROM records WHERE {pos}").fetchone()[0]
    c.close()
    return {"eligible": n, "scored": scored, "not_evaluable": n - scored,
            "unsupported": 0, "failed": 0, "positive_evidence": pos_n,
            "supported": ["S4", "H5", "A1", "A2", "A3", "A5"]}

def score_zenodo(path):
    c = duckdb.connect(path, read_only=True)
    n = c.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    # Agent-6 audited supported: S1 locations, S2 dates, S3 authors, S4 keywords,
    # H1 method, H4 reference, H5 description, A1 access_right, A2/A3 license_id,
    # E1/E2 related_identifiers, E2 supplement_tie, E3 grants, E4 version.
    evaluable_any = """(access_right IS NOT NULL OR description IS NOT NULL
      OR (keywords IS NOT NULL AND len(keywords)>0)
      OR (authors IS NOT NULL AND len(authors)>0)
      OR contributors OR locations OR dates OR grants OR related_identifiers
      OR (license_id IS NOT NULL) OR (version IS NOT NULL AND version<>'')
      OR (reference IS NOT NULL AND len(reference)>0) OR method IS NOT NULL)"""
    scored = c.execute(f"SELECT COUNT(*) FROM records WHERE {evaluable_any}").fetchone()[0]
    c.close()
    return {"eligible": n, "scored": scored, "not_evaluable": n - scored,
            "unsupported": 0, "failed": 0,
            "supported": ["S1","S2","S3","S4","H1","H4","H5","A1","A2","A3","E1","E2","E3","E4"]}

def score_canonical(path, table, captured):
    sigs = [s for s in captured if s not in R_SIGNALS and s in CANON_COL]
    c = duckdb.connect(path, read_only=True)
    n = c.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    if not sigs:
        c.close()
        return {"eligible": n, "scored": 0, "not_evaluable": 0, "unsupported": n,
                "failed": 0, "supported": []}
    cols = sorted({CANON_COL[s] for s in sigs})
    # available columns only
    have = {r[1] for r in c.execute(f'PRAGMA table_info("{table}")').fetchall()}
    cols = [col for col in cols if col in have]
    any_expr = " OR ".join(evaluable_expr(col) for col in cols) or "FALSE"
    scored = c.execute(f'SELECT COUNT(*) FROM "{table}" WHERE {any_expr}').fetchone()[0]
    c.close()
    return {"eligible": n, "scored": scored, "not_evaluable": n - scored,
            "unsupported": 0, "failed": 0, "supported": sigs}

rows = []
for rf in sorted(glob.glob(os.path.join(REG, "*.source.json"))):
    r = json.load(open(rf, encoding="utf-8"))
    label = r["repo_label"]; repo = r["repo"]; path = r["snapshot_path"]
    captured = r.get("captured_signals", [])
    tgt = r.get("prod_target", 0)
    if not path or not os.path.exists(path):
        if path is None and not [s for s in captured if s not in R_SIGNALS]:
            # unsupported repo, no snapshot (figshare/osf): all records unsupported
            rows.append((label, {"eligible": tgt, "scored": 0, "not_evaluable": 0,
                                  "unsupported": tgt, "failed": 0, "supported": [],
                                  "prod_target": tgt})); continue
        rows.append((label, {"error": "snapshot missing", "eligible": tgt})); continue
    try:
        if repo == "openaire":
            cov = score_openaire(path)
        elif repo == "zenodo":
            cov = score_zenodo(path)
        elif repo == "edi":
            # pre-scored binary flags over complete EML metadata: every record evaluable
            cc = duckdb.connect(path, read_only=True)
            n = cc.execute("SELECT COUNT(*) FROM share_evidence").fetchone()[0]
            cc.close()
            cov = {"eligible": n, "scored": n, "not_evaluable": 0, "unsupported": 0,
                   "failed": 0, "supported": [s for s in captured if s not in R_SIGNALS]}
        else:
            cov = score_canonical(path, r.get("table", "share_evidence"), captured)
    except duckdb.IOException:
        rows.append((label, {"error": "harvesting (file locked)", "eligible": r.get("prod_target", 0)})); continue
    except Exception as e:
        rows.append((label, {"error": f"{type(e).__name__}: {str(e)[:60]}", "eligible": r.get("prod_target", 0)})); continue
    cov["prod_target"] = r.get("prod_target", cov["eligible"])
    rows.append((label, cov))

print(f"{'repo':16s} {'eligible':>12s} {'scored':>12s} {'not_eval':>12s} {'unsup':>10s} {'sup#':>5s}")
tot = {"eligible":0,"scored":0,"not_evaluable":0,"unsupported":0,"failed":0}
for label, cov in rows:
    if "error" in cov:
        print(f"{label:16s}  {cov['error']}"); continue
    print(f"{label:16s} {cov['eligible']:>12,} {cov['scored']:>12,} {cov['not_evaluable']:>12,} {cov['unsupported']:>10,} {len(cov['supported']):>5d}")
    for k in tot: tot[k]+=cov[k]
print("-"*72)
print(f"{'TOTAL (ready)':16s} {tot['eligible']:>12,} {tot['scored']:>12,} {tot['not_evaluable']:>12,} {tot['unsupported']:>10,}")
reconc = tot['scored']+tot['not_evaluable']+tot['unsupported']+tot['failed']
print(f"reconcile eligible={tot['eligible']:,} vs scored+ne+unsup+failed={reconc:,}  {'OK' if reconc==tot['eligible'] else 'MISMATCH'}")
print(f"\nrepos composed: {sum(1 for _,c in rows if 'error' not in c)} / 11")
print(f"0.1.0 scored (whole corpus was): 15,712,272")
print(f"0.2.0 scored (ready repos):      {tot['scored']:,}")
