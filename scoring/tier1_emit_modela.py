"""Model A full emission — re-key all repos to production records.id, emit
conforming record-scores-csv-v1 sharded by sha256-record-id-mod-v1."""
import sys, os, glob, csv, hashlib, re
sys.path.insert(0, r"C:\Users\Shuha\shuputerdesktop\share-implementation\.worktrees\tier1-mapping")
import duckdb
from scoring.score_production_snapshot import build_score_digest, CSV_FIELDS
from scoring.tier1_score import _STATUS_NAME, score_unsupported_record

DROP=r"C:\Users\Shuha\projects\misc\share2-tier1"; XW=os.path.join(DROP,"xwalk.duckdb")
csv.field_size_limit(1<<24)
def shard_of(rid,n): return int.from_bytes(hashlib.sha256(rid.encode()).digest(),"big")%n
def strip_doi(x): return re.sub(r'^doi:','',x.lower())

def emit(repo, xrepo, xkey, score_glob, shards, run_id, norm, native_map=None,
         join_key=None):
    con=duckdb.connect(); con.execute("SET memory_limit='5GB';")
    con.execute(f"ATTACH '{XW}' AS xw (READ_ONLY);")
    join_projection=f", {join_key}" if join_key else ""
    xrows=con.execute(f"SELECT record_id, {xkey}{join_projection} FROM xw.crosswalk WHERE repository='{xrepo}'").fetchall()
    con.close()
    native={}
    for f in glob.glob(score_glob):
        with open(f,newline='',encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                k=native_map.get(row['record_id']) if native_map else norm(row['record_id'])
                if k is not None: native[k]=row
    out=os.path.join(DROP,"scores-prod",repo); os.makedirs(out,exist_ok=True)
    w=max(5,len(str(shards-1)))
    st=[open(os.path.join(out,f"{repo}-shard-{i:0{w}d}-of-{shards:0{w}d}.csv"),"w",newline='',encoding='utf-8') for i in range(shards)]
    wr=[csv.writer(s,lineterminator="\n",quoting=csv.QUOTE_MINIMAL) for s in st]
    for x in wr: x.writerow(CSV_FIELDS)
    c={"scored":0,"not_evaluable":0,"unsupported":0,"failed":0}
    for values in xrows:
        pid,xk=values[:2]; lookup_key=values[2] if join_key else xk
        si=shard_of(pid,shards); nr=native.get(norm(lookup_key) if native_map is None else lookup_key)
        if native_map is None and nr is None: nr=native.get(xk)
        if nr:
            b={"S":int(nr['stewardship_score']),"H":int(nr['harmonization_score']),"A":int(nr['access_score']),"R":int(nr['reusability_score']),"E":int(nr['engagement_score'])}
            sn=_STATUS_NAME[int(nr['status'])]; m={k:int(nr[k]) for k in("supported_mask","evaluable_mask","passed_mask","source_missing_mask","failed_mask")}
            dg=build_score_digest(score_run_id=run_id,shard_index=si,record_id=pid,source_record_key=xk,status=sn,total_score=int(nr['total_score']),bucket_scores=b,supported_mask=m['supported_mask'],evaluable_mask=m['evaluable_mask'],passed_mask=m['passed_mask'],source_missing_mask=m['source_missing_mask'],failed_mask=m['failed_mask'],evidence_sha256=None,error_code=None)
            wr[si].writerow([run_id,pid,si,xk,nr['status'],nr['total_score'],b['S'],b['H'],b['A'],b['R'],b['E'],m['supported_mask'],m['evaluable_mask'],m['passed_mask'],m['source_missing_mask'],m['failed_mask'],"","",dg,"",""])
            c[sn]=c.get(sn,0)+1
        else:
            tombstone=score_unsupported_record(
                record_id=pid,source_record_key=xk or pid,score_run_id=run_id,
                shard_index=si,reason="native_key_absent_from_rich_harvest")
            wr[si].writerow([tombstone[f] for f in CSV_FIELDS])
            c["unsupported"]+=1
    for s in st: s.close()
    return c

# edi packageid -> doi_norm map
con=duckdb.connect(); con.execute(f"ATTACH '{DROP}/snapshots/edi.db' AS e (READ_ONLY);")
edi_map={r[0]: strip_doi(r[1]) for r in con.execute("SELECT packageid, doi FROM e.share_evidence WHERE doi IS NOT NULL").fetchall()}
con.close()

ID=lambda x:x
jobs=[
 ("sra","sra","acc",4,ID),("clinicaltrials","ClinicalTrials.gov","acc",8,ID),
 ("geo","geo","acc",4,ID),
 ("zenodo","zenodo","doi_norm",8,strip_doi),("dryad","dryad","doi_norm",4,strip_doi),
]
for repo,xrepo,xk,sh,norm in jobs:
    c=emit(repo,xrepo,xk,f"{DROP}/scores/{repo}/*.csv",sh,f"tier1-0.3.0-{repo}",norm)
    tot=sum(c.values()); print(f"{repo:14s} rows={tot:>9,}  scored={c.get('scored',0):>9,} not_eval={c.get('not_evaluable',0):>6,}")
# OpenNeuro joins the rich ds accession while emitting the production DOI as
# the frozen source_record_key required by the release identity gate.
c=emit("openneuro","OpenNeuro","doi_norm",f"{DROP}/scores/openneuro/*.csv",2,
       "tier1-0.3.0-openneuro",ID,join_key="on_ds")
print(f"{'openneuro':14s} rows={sum(c.values()):>9,}  scored={c.get('scored',0):>9,} not_eval={c.get('not_evaluable',0):>6,}")
# edi via native_map
c=emit("edi","edi","doi_norm",f"{DROP}/scores/edi/*.csv",4,"tier1-0.3.0-edi",strip_doi,native_map=edi_map)
print(f"{'edi':14s} rows={sum(c.values()):>9,}  scored={c.get('scored',0):>9,} not_eval={c.get('not_evaluable',0):>6,}")
