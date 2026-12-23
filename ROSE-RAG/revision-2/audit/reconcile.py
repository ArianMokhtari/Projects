"""Audit archived outputs; no generation, retrieval, model fitting or API calls."""
from pathlib import Path
import csv, io, json, zipfile, hashlib, collections, math
from decimal import Decimal
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def res(pattern):
    mm=list((ROOT/'inputs').glob(pattern));assert len(mm)==1
    p=mm[0]
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        m=json.loads(z.read('SHA256_MANIFEST.json'))
        assert set(z.namelist())==set(m)|{'SHA256_MANIFEST.json'} and len(z.namelist())==len(set(z.namelist()))
        assert all(sha(z.read(k))==v for k,v in m.items())
        data={k:z.read(k) for k in m}
    return p,data
def rows(data,n):return list(csv.DictReader(io.StringIO(data[n].decode())))
def eq(a,b,t=1e-10):assert abs(float(a)-float(b))<t,(a,b)
def main():
    if not __debug__:
        raise SystemExit("Verification requires assertions. Disable -O, -OO and PYTHONOPTIMIZE.")
    # Earlier aggregate source archives: verify exact lineage without refitting.
    old=json.loads((ROOT/'audit/dev10_original_record.json').read_text())
    for n,h in old['source_hashes'].items():
        p,a=res(n);assert sha(p.read_bytes())==h
    p,d=res('*DEV_11_APPLICABILITY*.zip')
    s=json.loads(d['protocol.json']);r=json.loads(d['report.json']);assert sha(canon(s))==r['spec_sha256']
    ids=s['instance_ids'];methods=s['policy_methods'];comp=s['deployable_comparators'];reg=s['regimes']
    assert ids==list(range(30000,30100)) and len(methods)==11 and len(comp)==9
    assert r['status']=='COMPLETE_CONTROLLED_APPLICABILITY_STUDY_AUTHOR_EXECUTED'
    records=rows(d,'all_instance_regime_rows.csv')
    fields=['risk','wrong','abstain','cost','queries','coverage','weighted_abstention_loss']
    X=np.full((100,11,3,4,len(fields)),np.nan);keys=set()
    for x in records:
        i=ids.index(int(x['instance_id']));m=methods.index(x['method']);j=reg.index(x['scenario']);assert j==int(x['scenario_index'])
        c=2*s['priors'].index(float(x['prior']))+s['abstention_losses'].index(float(x['abstention_cost']))
        k=(i,m,j,c);assert k not in keys;keys.add(k)
        X[k]=[float(x[f]) for f in fields]
    assert len(keys)==13200 and np.isfinite(X).all()
    err=np.max(abs(X[...,0]-X[...,1]-X[...,3]-X[...,-1]));assert err<1e-10
    eq(np.max(abs(X[...,2]+X[...,5]-1)),0)
    Z=X.mean(axis=3);h=methods.index('HCRROSE');ci=[methods.index(m) for m in comp]
    D=Z[:,h:h+1,:,0]-np.take(Z[...,0],ci,axis=1)
    means=D.mean(axis=0)
    rng=np.random.default_rng(s['bootstrap_seed'])
    w=rng.multinomial(100,np.full(100,.01),size=s['bootstrap_repetitions'])/100
    bs=(w@D.reshape(100,-1)).reshape(len(w),len(ci),3)
    radius=float(np.quantile(np.max(abs(bs-means),axis=(1,2)),.95));eq(radius,r['simultaneous_95_radius_regime_and_all_mixtures'])
    W=X[...,0].max(axis=(2,3));WD=W[:,h:h+1]-W[:,ci];wm=WD.mean(axis=0)
    wr=float(np.quantile(np.max(abs(w@WD-wm),axis=1),.95));eq(wr,r['simultaneous_95_radius_worst_12_cell'])
    # Check every reported contrast, every grid point and every equal-weight ranking.
    gg=rows(d,'mixture_grid_summary.csv');pp=rows(d,'mixture_paired_comparisons.csv')
    assert len(gg)==232 and len(pp)==232*9
    grids=[(a/20,b/20,(20-a-b)/20) for a in range(21) for b in range(21-a)]+[(1/3,)*3]
    counts=[0,0];seen=set()
    for k,g in enumerate(gg):
        assert int(g['mixture_id'])==k
        wt=np.array(grids[k])
        for a,b in zip(wt,[g['stable_weight'],g['failure_weight'],g['compensation_weight']]):eq(a,b)
        dd=means@wt
        strict=int(max(dd)<-1e-10);supp=int(max(dd+radius)<-1e-10)
        assert strict==int(g['HCR_strictly_beats_all']) and supp==int(g['HCR_simultaneous_upper_below_all'])
        if k<231:counts[0]+=strict;counts[1]+=supp
        else:assert strict and supp
    assert counts==[131,59]
    for v in pp:
        k=int(v['mixture_id']);j=comp.index(v['comparator']);assert (k,j) not in seen;seen.add((k,j));a=float(means[j]@np.array(grids[k]));eq(a,v['hcr_minus_comparator']);eq(a-radius,v['simultaneous_low']);eq(a+radius,v['simultaneous_high'])
    ranking={}
    for v in rows(d,'equal_weight_ranking.csv'):
        m=methods.index(v['method'])
        avg=Z[:,m].mean(axis=(0,1))
        for k,key in enumerate(fields):eq(avg[k],v[key])
        eq(W[:,m].mean(),v['mean_worst_12_cell_risk'])
        ranking[v['method']]={key:float(v[key]) for key in fields+['mean_worst_12_cell_risk']}
    assert set(ranking)==set(methods)
    reg_out={}
    for v in rows(d,'regime_paired_comparisons.csv'):
        j=comp.index(v['comparator']);k=reg.index(v['regime'])
        eq(means[j,k],v['hcr_minus_comparator']);eq(means[j,k]-radius,v['simultaneous_low']);eq(means[j,k]+radius,v['simultaneous_high'])
        reg_out.setdefault(v['comparator'],{})[v['regime']]=[float(v[k]) for k in ('hcr_minus_comparator','simultaneous_low','simultaneous_high')]
    worst_out={}
    for v in rows(d,'worst_12_cell_comparisons.csv'):
        j=comp.index(v['comparator']);eq(wm[j],v['HCR_minus_comparator_worst_12_cell_risk']);eq(wm[j]-wr,v['simultaneous_low']);eq(wm[j]+wr,v['simultaneous_high']);worst_out[v['comparator']]=[float(v[k]) for k in ('HCR_minus_comparator_worst_12_cell_risk','simultaneous_low','simultaneous_high')]
    audit=rows(d,'solver_audit.csv');assert len(audit)==400
    assert all(float(v['static_value'])<=float(v['hcr_value'])+1e-10 and float(v['hcr_value'])<=float(v['rect_value'])+1e-10 for v in audit)
    div=rows(d,'HCR_Rect_path_diagnostics.csv');assert len(div)==1200
    base=[v for v in div if v['scenario_index']=='0'];assert len(base)==400
    assert sum(int(v['any_complete_path_different']) for v in base)==337
    assert sum(int(v['root_action_different']) for v in base)==2
    sim={'input_sha256':sha(p.read_bytes()),'spec_sha256':r['spec_sha256'],'n':100,'rows':len(keys),'max_loss_identity_error':float(err),'hierarchy_cases':len(audit),'bootstrap_radius':radius,'worst_bootstrap_radius':wr,'equal_weight_ranking':ranking,'equal_weight_paired_contrasts':{m:[float(means[j].mean()),float(means[j].mean()-radius),float(means[j].mean()+radius)] for j,m in enumerate(comp)},'regime_paired_contrasts':reg_out,'worst_contrasts':worst_out,'grid_strict':counts[0],'grid_supported':counts[1],'grid_total':231,'different_complete_trees':337,'different_root_actions':2,'tree_total':400,'simplex_area_point':r['point_estimate_preference_region']['normalized_simplex_area'],'simplex_area_supported':r['simultaneous_band_preference_region']['normalized_simplex_area']}
    # Actual D-Validate pilot, all 12 rows, no dropped failure cases.
    p,d=res('*DEV_12_PILOT*.zip');r=json.loads(d['report.json']);s=json.loads(d['protocol.json'])
    assert sha(canon(s))==r['spec_sha256'] and r['status']=='COMPLETE_BOUNDED_REAL_RETRIEVAL_PILOT'
    assert all(s[k] for k in ('no_HCR_policy_evaluation','no_test_access','no_reserve_access','no_refit','no_scientific_gate_passed'))
    assert r['no_HCR_comparison'] and r['key_accounting_complete'] and r['unsettled_paid_posts']==0
    t=rows(d,'anonymized_pilot_rows.csv');assert len(t)==12 and sorted(int(x['sample_index']) for x in t)==list(range(1,13))
    ca=collections.Counter(x['candidate_status'] for x in t);ra=collections.Counter(x['retrieve_all_status'] for x in t)
    assert ca==r['candidate_only_outcomes'] and ra==r['retrieve_all_outcomes']
    pairs=collections.Counter(x['candidate_status']+' -> '+x['retrieve_all_status'] for x in t);assert pairs==r['paired_status_counts']
    complete=[x for x in t if all(x[src+'_retrieval_status'] in ('OK','EMPTY') for src in ('S1','S2','S3'))]
    assert len(complete)==7 and all(x['S1_retrieval_status']=='TECHNICAL_FAILURE' for x in t if x not in complete)
    assert all(x['retrieve_all_status']=='TECHNICAL_ABSTAIN' for x in t if x not in complete)
    answers=[x for x in t if x['retrieve_all_status'] in ('CORRECT','INCORRECT')]
    assert len(answers)==4 and all(x['same_answer_exact']=='True' and x['candidate_status']==x['retrieve_all_status'] for x in answers)
    sm={}
    for src in ('S1','S2','S3'):
        c=collections.Counter(x[src+'_retrieval_status'] for x in t);assert c==r['source_summary'][src]['retrieval_counts']
        v=collections.Counter(x[src+'_evidence_verdict'] for x in t);assert v==r['source_summary'][src]['evidence_verdicts']
        h=sum(int(x[src+'_physical_requests_known']) for x in t);assert h==r['source_summary'][src]['known_physical_requests']
        by={}
        for y in ('CORRECT','INCORRECT'):
            subset=[x for x in t if x['candidate_status']==y];obs=[int(x[src+'_E']) for x in subset if x[src+'_E']!='']
            by[y]={'n':len(subset),'observed':len(obs),'support':sum(obs),'missing':len(subset)-len(obs)}
            v=r['source_summary'][src]['support_by_initial_reference_agreement'][y];assert (len(obs),sum(obs),len(subset)-len(obs))==(v['known_E'],v['support'],v['unknown_E'])
        a,b=by['CORRECT'],by['INCORRECT']
        sm[src]={'retrieval_counts':dict(c),'physical_requests':h,'by_initial_label':by,'gap_identification_bounds':[a['support']/a['n']-(b['support']+b['missing'])/b['n'],(a['support']+a['missing'])/a['n']-b['support']/b['n']]}
    delta=(ra['CORRECT']-ca['CORRECT'])/12;eq(delta,r['paired_correctness_delta_bounds_retrieve_all_minus_candidate'][0])
    cost=Decimal(r['new_paid_cost_settled_usd']);assert cost==Decimal('0.091101304') and cost<=Decimal(s['max_new_paid_usd'])
    expected_post=12+sum(x[src+'_retrieval_status']=='OK' for x in t for src in ('S1','S2','S3'))+len(complete)+12
    assert expected_post==r['settled_paid_posts']==61 # final answer judgments reused for 4 byte-identical answers
    pilot={'input_sha256':sha(p.read_bytes()),'spec_sha256':r['spec_sha256'],'n':12,'candidate':dict(ca),'retrieve_all':dict(ra),'paired_counts':dict(pairs),'accuracy_delta':delta,'complete_retrieval':7,'same_answer_count':4,'changed_answers':0,'candidate_coverage':1.0,'retrieve_all_coverage':4/12,'candidate_selective_accuracy':8/12,'retrieve_all_selective_accuracy':3/4,'sources':sm,'settled_paid_posts':61,'settled_paid_cost_usd':str(cost),'remaining_from_2_50_usd_conditional_no_other_spend':str(Decimal('2.50')-cost),'elapsed_seconds':r['elapsed_this_session_seconds']}
    out={'stage':'DEV-13','status':'AUDIT_COMPLETE_NO_NEW_EXPERIMENTS','additional_api_cost_usd':'0','prior_dev10':old,'dev11':sim,'dev12':pilot,'limitations':['Checks archived sanitized outputs and aggregate provenance, not private raw retrieval text, original QA judgments or source generation.','Recomputes paired bootstrap from saved modeled risks; no generation/solver rerun.','DEV12 is a descriptive 12-cluster D-Validate pilot of candidate only and fixed all-source correction; no adaptive HCR evaluation or human gold.','No held-out official test, no final channel representation or scientific gate authorization.']}
    (ROOT/'audit'/'DEV13_evidence.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(f"Verified 9 archived inputs, {len(keys):,} synthetic rows and {len(t)} pilot rows.")
    print(f"Mixtures: {counts[0]} strict wins and {counts[1]} simultaneously supported wins out of {len(gg) - 1}.")
    print(f"Archived pilot: {expected_post} settled requests, USD {cost}. This audit made no API calls.")
if __name__=='__main__':main()
