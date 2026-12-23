"""Reproduce the supplemental descriptive calculations from sanitized DEV reports.
No network, no private question texts or test data, no model calls."""
import csv, hashlib, json, zipfile
from pathlib import Path
from statistics import median
import sys
D=Path(__file__).resolve().parent
def sha(x): return hashlib.sha256(x).hexdigest()
def load_archive(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('SHA256_MANIFEST.json'))
        for name,value in manifest.items(): assert sha(z.read(name))==value,(path,name)
        return {name:z.read(name) for name in manifest}
def readjson(x): return json.loads(x)
def main():
    if not __debug__:
        raise SystemExit("Verification requires assertions. Disable -O, -OO and PYTHONOPTIMIZE.")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else D.parent / "inputs"
    sources={}
    def one(pattern):
        matches=list(root.glob(pattern))
        assert len(matches)==1,(pattern,matches)
        p=matches[0]
        sources[p.name]=sha(p.read_bytes())
        return load_archive(p)
    retrieval=readjson(one('*DEV_03B_RETRIEVAL_SEND_ME_20261219T052617*.zip')['report.json'])
    ass=readjson(one('*DEV_03F_AUDIT*.zip')['report.json'])
    pred=readjson(one('*DEV_04_PREDICTIVE*.zip')['report.json'])
    readiness=readjson(one('*DEV_05_READINESS*.zip')['report.json'])
    inventory=readjson(one('*DEV_06_CORRECTION*.zip')['report.json'])
    feasibility=readjson(one('*DEV_07_Scientific_Feasibility_Review*.zip')['audit.json'])
    scale=one('*DEV_09_Offline_Scalability_Results.zip')
    scale_rows=list(csv.DictReader(scale['shortlist_results.csv'].decode().splitlines()))
    depth_rows=list(csv.DictReader(scale['scaling_results.csv'].decode().splitlines()))
    parity_rows=list(csv.DictReader(scale['frozen_parity.csv'].decode().splitlines()))
    for stage in (retrieval,ass,pred,readiness,inventory):
        assert not stage.get('test_content_read',False)
        assert not stage.get('D_Validate_content_read',False)
        assert not stage.get('D_Reserve_content_read',False)
    assert not feasibility['test_read'] and not feasibility['validation_read']
    assert not feasibility['representation_selected'] and not feasibility['scientific_gate_passed']
    assert not inventory['corrected_answer_scores_computed'] and not inventory['baseline_tuning_completed']
    rs=[]
    for source in ('S1','S2','S3'):
        c=retrieval['source_summary'][source]['status_counts']
        assert sum(c.values())==499 and not c['PENDING']
        rs.append(dict(source=source,planned=499,ok=c['OK'],empty=c['EMPTY'],technical_failure=c['TECHNICAL_FAILURE']))
    assert sum(x['ok'] for x in rs)==1454 and sum(x['empty'] for x in rs)==11 and sum(x['technical_failure'] for x in rs)==32
    # Fresh short calculation: arbitrary completion of missing E but not missing Y.
    # Among each known-Y group, support proportion is bounded by s/n and (s+m)/n.
    # Sharp gap across unconstrained binary E completions for this fixed cohort.
    orientation=[]
    for source in ('S1','S2','S3'):
        a=pred['missingness_by_Y_and_source']['1'][source]
        b=pred['missingness_by_Y_and_source']['0'][source]
        assert a['n']==349 and b['n']==98
        alo,ahi=a['support']/a['n'],(a['support']+a['missing'])/a['n']
        blo,bhi=b['support']/b['n'],(b['support']+b['missing'])/b['n']
        lo,hi=alo-bhi,ahi-blo
        assert lo>0 and all(abs(x-y)<1e-12 for x,y in zip((alo,ahi),a['support_bounds']))
        assert all(abs(x-y)<1e-12 for x,y in zip((blo,bhi),b['support_bounds']))
        orientation.append(dict(source=source,y1_n=a['n'],y1_support=a['support'],y1_missing=a['missing'],y0_n=b['n'],y0_support=b['support'],y0_missing=b['missing'],alpha_low=alo,alpha_high=ahi,beta_low=blo,beta_high=bhi,gap_low=lo,gap_high=hi))
    sc=ass['transfer_screen']['overall']
    assert sc['joint_valid']==148 and sc['n']==150
    assert ass['complete_triples']['all']['complete_binary_triples']==460
    assert pred['primary']['n']==415 and pred['primary']['Y_counts']=={'0':89,'1':326}
    assert pred['primary']['clusters']==169
    assert feasibility['prior_counts']=={'0.25':1,'0.265625':13,'0.8239164086687306':481,'None':4}
    assert len(feasibility['reference'])==5
    assert all(r['reference_HCR_Rect_different_tree_questions']==0 for r in feasibility['reference'])
    assert feasibility['primary_low_belief_n']==8 and feasibility['primary_low_belief_clusters']==8
    assert inventory['workload']['unique_correction_inputs_all']==3342
    assert len(scale_rows)==54 and len(parity_rows)==432
    m10=[r for r in scale_rows if int(r['m'])==10]
    m32=[r for r in scale_rows if int(r['m'])==32]
    assert len(m10)==6 and len(m32)==6 and all(not r['actual_regret'] for r in m32)
    assert all(float(r['upper'])<=float(r['depth3_upper'])+2e-9 for r in scale_rows)
    scale_summary=dict(m10_exact_states=59049,m10_shortlist_states=int(m10[0]['states']),m10_paired_median_speedup=median(float(r['timing_ratio']) for r in m10),m10_shortlist_max_regret=max(float(r['actual_regret']) for r in m10),m32_shortlist_median_seconds=median(float(r['seconds']) for r in m32),m32_shortlist_max_certificate_width=max(float(r['certificate_gap']) for r in m32),parity_exact_cases=144,parity_max_error=max(float(r['parity_error']) for r in parity_rows))
    out=dict(stage='DEV-10',status='CONSOLIDATION_COMPLETE_SCOPE_AMENDMENT_PROPOSED_NOT_APPROVED',usd_additional_paid_api=0,usd_remaining_author_cap=2.50,source_hashes=sources,retrieval=rs,orientation_known_Y=orientation,complete_binary_triples=460,cohort_complete_knownY=415,cohort_knownY=447,cohort_planned=499,cross_assessor_binary_agreement=dict(n=150,joint_valid=148,agreement=sc['binary_agreement'],kappa=sc['kappa_binary']),frozen_predictive=pred['primary']['paired_cluster_bootstrap']['differences'],reference=feasibility['reference'],reference_J33_bounds=feasibility['reference_J33_bounds'],J33_sensitivity=[r for r in feasibility['complete_case_diagnostics'] if r['library']=='J33'],scale_summary=scale_summary,limitations=['Known operational Y only; orientation bounds are finite-cohort outcome identification intervals for arbitrary missing E, not confidence intervals.','No held-out corrected-QA evaluation, no final representation selection, no scientific gate approval.','Source names do not establish independent corpora or conditional independence.','No exact benchmark at m>10; Shortlist-7 timing excludes optional lower-bound computation.'])
    (D/'consolidated_evidence.json').write_text(json.dumps(out,indent=2))
    with open(D/'orientation_missing_E_bounds.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(orientation[0]));w.writeheader();w.writerows(orientation)
    print(json.dumps({'orientation':orientation,'scaling':scale_summary,'total_cells':sum(x['planned'] for x in rs),'status':out['status']},indent=2))
if __name__=='__main__': main()
