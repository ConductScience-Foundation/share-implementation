"""0.4.0 R-bucket scoring: apply the VALIDATED R detectors (Rc1/Rc3/Rc4/Rc7/Rc8)
to depositor file lists from Agent 5's record_files sidecars. Rubric map:
R1<-Rc1(doc), R2<-Rc3(code), R3<-Rc4(manifest), R4<-Rc7(non-opaque), R5<-Rc8(named).
Reuses share2val.measure.zenodo_founding detectors verbatim (no reimplementation)."""
import sys, os
sys.path.insert(0, r"C:\Users\Shuha\shuputerdesktop\sharescore\.worktrees\share2-production-scoring\validation\share2")
from share2val.measure.zenodo_founding import (
    r_documentation_file, r_analysis_code, r_package_manifest,
    r_non_opaque_packaging, r_named_files)
import duckdb

R_DETECTORS = {  # rubric signal -> (detector, source_detector_id)
    "R1": (r_documentation_file, "Rc1"), "R2": (r_analysis_code, "Rc3"),
    "R3": (r_package_manifest, "Rc4"), "R4": (r_non_opaque_packaging, "Rc7"),
    "R5": (r_named_files, "Rc8")}

def score_r(filenames):
    """filenames: list[str] -> {R1..R5: True|False|None}. None if no observable files."""
    rec = {"files": [{"key": fn} for fn in filenames] if filenames else [], "metadata": {}}
    return {sig: fn(rec) for sig, (fn, _) in R_DETECTORS.items()}

def score_sidecar(files_db, table="record_files", key="record_id"):
    """Return {record_key: {R1..R5}} for every record in a sidecar."""
    c = duckdb.connect(files_db, read_only=True)
    rows = c.execute(f"SELECT {key}, file_name FROM {table} WHERE file_name IS NOT NULL").fetchall()
    c.close()
    byrec = {}
    for rk, fn in rows:
        byrec.setdefault(rk, []).append(fn)
    return {rk: score_r(fns) for rk, fns in byrec.items()}

if __name__ == "__main__":
    FILES = r"C:\Users\Shuha\projects\misc\share2-tier1\files"
    sc = score_sidecar(os.path.join(FILES, "openneuro.files.db"))
    n = len(sc)
    from collections import Counter
    tallies = {sig: Counter() for sig in R_DETECTORS}
    for states in sc.values():
        for sig, v in states.items():
            tallies[sig][v] += 1
    print(f"OpenNeuro R scoring: {n} records with files")
    for sig in ["R1", "R2", "R3", "R4", "R5"]:
        t = tallies[sig]
        pres = t.get(True, 0); ab = t.get(False, 0); ne = t.get(None, 0)
        print(f"  {sig} ({R_DETECTORS[sig][1]}): present {pres:>4} ({100*pres/n:4.1f}%)  absent {ab:>4}  n/a {ne}")
    # example: a record's R profile + files
    ex = next(iter(sc)); print(f"\n  example {ex}: {sc[ex]}")
