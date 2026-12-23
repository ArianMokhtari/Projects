"""Secondary exploratory approximation, added after initial depth runs.
Use a fixed seven-source shortlist by worst-model Hellinger separation per query cost,
then solve HCR exactly on that subset. No outcome-dependent tuning or seed filtering.
"""
from benchmark import *
S=7
def main():
    source=json.loads((DIR/'synthetic_instances.json').read_text())
    old=list(csv.DictReader(open(DIR/'scaling_results.csv')))
    records=[]
    for inst in source:
        for m in SOURCE_COUNTS:
            p=np.array(inst['channels'])[:,:,:m]; c=np.array(inst['costs'])[:m]
            t=time.perf_counter()
            bc=np.sqrt(p[:,0]*p[:,1])+np.sqrt((1-p[:,0])*(1-p[:,1]))
            scores=np.min(-2*np.log(np.clip(bc,1e-300,1)),axis=0)/np.maximum(c,1e-15)
            chosen=sorted(sorted(range(m),key=lambda i:(-scores[i],i))[:S])
            selection_seconds=time.perf_counter()-t
            s=solve(p[:,:,chosen],c[chosen],.55,.20,len(chosen))
            subset_risk=s['upper']
            # The exact reduced problem gives a feasible full problem policy;
            # its equal internal lower and upper is NOT a full problem certificate.
            match=[r for r in old if r['regime']==inst['regime'] and int(r['seed'])==inst['seed'] and int(r['m'])==m and r['method']=='depth_3']
            assert len(match)==1
            r=match[0]; lower=s['lower'] if len(chosen)==m else float(r['lower'])
            exact=float(r['exact_risk']) if r['exact_risk'] else None
            assert lower<=subset_risk+TOL
            if exact is not None: assert exact<=subset_risk+TOL
            root=s['root_action']; root=3+chosen[root-3] if root>=3 else root
            records.append(dict(regime=inst['regime'],seed=inst['seed'],m=m,K=3,A=2,method='shortlist_7',
                selected_count=len(chosen), selected_sources=';'.join(str(i+1) for i in chosen),lower=lower,upper=subset_risk,
                root_action=root,states=s['states'],query_candidates=s['query_candidates'],seconds=s['seconds']+selection_seconds,
                independently_evaluated_risk=s['independently_evaluated_risk'],certificate_gap=max(0,subset_risk-lower),
                exact_risk=exact,actual_regret=None if exact is None else max(0,subset_risk-exact),
                root_agreement=None if exact is None else int(root==int(next(e['root_action'] for e in old if e['regime']==inst['regime'] and int(e['seed'])==inst['seed'] and int(e['m'])==m and e['method']=='exact'))),
                state_ratio=None if exact is None else 3**m/s['states'],
                timing_ratio=None if exact is None else float(next(e['seconds'] for e in old if e['regime']==inst['regime'] and int(e['seed'])==inst['seed'] and int(e['m'])==m and e['method']=='exact'))/(s['seconds']+selection_seconds),
                depth3_upper=float(r['upper'])))
    rows_out(DIR/'shortlist_results.csv',records)
    print("ALL SHORTLIST CHECKS PASSED", len(records))
if __name__=="__main__": main()
