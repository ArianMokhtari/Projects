"""ROSE-RAG R2: bounded-depth HCR, offline product-channel scaling.
Run: python benchmark.py (NumPy only; no API/network, no QA data).
"""
import csv, json, math, time, platform, hashlib
from pathlib import Path
import numpy as np
from functools import lru_cache

DIR = Path(__file__).resolve().parent
TOL = 2e-9
SEEDS = (101, 202, 303)
SOURCE_COUNTS = (3, 5, 7, 8, 10, 12, 16, 24, 32)
REGIMES = ("moderate", "strong")
DEPTHS = (1, 2, 3)
MAX_EXACT_M = 10

def solve(p, c, b, lam, depth):
    """p[k,y,i]=P(E_i=1|Y=y,k), strictly positive product models.
    Exact lower/upper when depth=m; otherwise stop at cutoff, certify regret.
    Cache by exact observation assignment (not rounded posterior).
    """
    p = np.asarray(p, float); c = np.asarray(c, float)
    K, _, m = p.shape
    assert 0 < b < 1 and 0 <= lam <= .5 and (p>0).all() and (p<1).all()
    assert p.shape == (K,2,m) and np.all(c>=0) and 0 <= depth <= m
    powers = [3**i for i in range(m)]
    bc2 = (np.sqrt(p[:,0]*p[:,1])+np.sqrt((1-p[:,0])*(1-p[:,1])))**2
    bc2 = np.minimum(bc2,1.0)
    # product of BC squared for all unqueried channels; update along each edge.
    cache = {}; n_actions = 0
    def rec(key, rem, post, overlap, left):
        nonlocal n_actions
        if key in cache: return cache[key]
        g = np.array([post.max(), 1-post.min(), lam])
        act = int(np.argmin(g)); stop=float(g[act])
        if not rem:
            out=(stop,stop,act)
        elif left==0:
            # Nature can retain any feasible full model. Even with model known
            # and all residual evidence free, Bayes selective risk has this lower bound.
            s = np.clip(4*post*(1-post)*overlap,0,1)
            oracle = float(np.max(lam*s/(1+np.sqrt(1-s)))) # stable form
            low = min(stop, min(c[i] for i in rem)+oracle)
            out=(low,stop,act)
        else:
            lo=hi=stop
            n_actions+=len(rem)
            for i in rem:
                newrem=tuple(j for j in rem if j!=i)
                r=(1-post)*p[:,0,i]+post*p[:,1,i]
                o=overlap/bc2[:,i]
                l0,u0,_=rec(key+powers[i],newrem,post*(1-p[:,1,i])/(1-r),o,left-1)
                l1,u1,_=rec(key+2*powers[i],newrem,post*p[:,1,i]/r,o,left-1)
                ql=float(c[i]+np.max((1-r)*l0+r*l1))
                qu=float(c[i]+np.max((1-r)*u0+r*u1))
                lo=min(lo,ql)
                if qu<hi: hi,act=qu,3+i
            out=(lo,hi,act)
        cache[key]=out
        return out
    t=time.perf_counter()
    lo,hi,act=rec(0,tuple(range(m)),np.full(K,b),np.prod(bc2,axis=1),depth)
    seconds=time.perf_counter()-t
    assert lo <= hi+TOL
    expected=sum(math.comb(m,t)*2**t for t in range(depth+1))
    assert len(cache)==expected
    # Independent evaluation of the returned policy: recompute its posterior
    # from all assigned observations, rather than the solver's incremental updates.
    def eval_policy(key, h):
        w=np.broadcast_to([1-b,b],(K,2)).copy()
        for i,e in h: w *= p[:,:,i] if e else 1-p[:,:,i]
        B=w[:,1]/w.sum(1)
        a=cache[key][2]
        if a<3: return float([B.max(),1-B.min(),lam][a])
        i=a-3
        assert i not in {j for j,_ in h}
        r=(1-B)*p[:,0,i]+B*p[:,1,i]
        return float(c[i]+np.max((1-r)*eval_policy(key+powers[i],h+((i,0),))+r*eval_policy(key+2*powers[i],h+((i,1),))))
    evaluated=eval_policy(0,())
    assert abs(evaluated-hi)<TOL
    return dict(lower=lo, upper=hi, root_action=act, states=len(cache), query_candidates=n_actions,
                seconds=seconds, independently_evaluated_risk=evaluated,
                certificate_gap=max(0,hi-lo))

def family(seed, regime):
    """New controlled scaling instances; NOT historical S3 parameters.
    Three complete product models, strictly positive rows, nested source prefixes.
    Fixed seeds and regimes; no fitted data or selection by results.
    """
    rng=np.random.default_rng(seed)
    m=max(SOURCE_COUNTS); a=rng.uniform(-.075,.075,m)
    strength=rng.uniform(.14,.28,m) if regime=="moderate" else rng.uniform(.26,.41,m)
    nominal=np.stack([.5+a-strength,.5+a+strength])
    # adverse, nominal, optimistic complete scenarios, bounded to full support.
    shift=rng.uniform(.025,.075,m)
    adversarial=nominal+np.stack([shift,-shift])
    alternative=nominal+np.stack([-shift*.6,shift*.6])+rng.uniform(-.035,.035,(2,m))
    p=np.clip(np.stack([nominal,adversarial,alternative]),.025,.975)
    c=rng.uniform(.003,.025,m)
    return p,c

def check_results(r, exact):
    prev=None
    for d,s in r:
        if prev is not None:
            assert s['lower']>=prev['lower']-TOL
            assert s['upper']<=prev['upper']+TOL
        prev=s
        if exact is not None: assert s['lower']-TOL<=exact['upper']<=s['upper']+TOL
    if exact is not None: assert abs(exact['lower']-exact['upper'])<TOL

def rows_out(path, rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def decorate(s, exact):
    return dict(**s, exact_risk=None if exact is None else exact['upper'],
                actual_regret=None if exact is None else max(0,s['upper']-exact['upper']),
                root_agreement=None if exact is None else int(s['root_action']==exact['root_action']),
                state_ratio=None if exact is None else exact['states']/s['states'],
                timing_ratio=None if exact is None else exact['seconds']/s['seconds'])

def main():
    fixture=json.loads((DIR/'frozen_product_fixtures.json').read_text())
    parity=[]
    for r in fixture['archived_grid']:
        p=np.array(fixture['models'][r['library']])
        c=np.array(fixture['costs'])*float(r['gamma'])
        b=float(r['b0']); lam=float(r['lambdaA'])
        exact=solve(p,c,b,lam,3)
        assert abs(exact['upper']-float(r['hcr']))<TOL
        ds=[(d,solve(p,c,b,lam,d)) for d in (1,2)]+[(3,exact)]
        check_results(ds,exact)
        for d,s in ds: parity.append(dict(library=r['library'], b0=b,lambdaA=lam,gamma=float(r['gamma']),depth=d,archived_hcr=float(r['hcr']),parity_error=abs(exact['upper']-float(r['hcr'])),**decorate(s,exact)))
    rows_out(DIR/'frozen_parity.csv',parity)
    print(f"Frozen product HCR parity passed: {len(parity)//3} cases",flush=True)
    records=[]; models=[]
    for regime in REGIMES:
        for seed in SEEDS:
            p,c=family(seed,regime); models.append(dict(seed=seed,regime=regime,channels=p.tolist(),costs=c.tolist()))
            for m in SOURCE_COUNTS:
                pp=p[:,:,:m]; cc=c[:m]
                ds=[(d,solve(pp,cc,.55,.20,d)) for d in DEPTHS]
                exact=(ds[-1][1] if m==3 else solve(pp,cc,.55,.20,m)) if m<=MAX_EXACT_M else None
                check_results(ds,exact)
                for d,s in ds:
                    records.append(dict(regime=regime,seed=seed,m=m,K=3,A=2,method=f"depth_{d}",depth=d,**decorate(s,exact)))
                if exact is not None:
                    records.append(dict(regime=regime,seed=seed,m=m,K=3,A=2,method="exact",depth=m,**decorate(exact,exact)))
                print(f"{regime} seed={seed} m={m}: exact={None if exact is None else round(exact['upper'],6)} d3={ds[-1][1]['upper']:.6f} gap={ds[-1][1]['certificate_gap']:.6f}",flush=True)
                rows_out(DIR/'scaling_results.csv',records)
    (DIR/'synthetic_instances.json').write_text(json.dumps(models,indent=2))
    metadata=dict(status="completed", numpy=np.__version__, python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),clock="perf_counter",time_scope="solver only; independent policy evaluation excluded",horizon_exact_limit=MAX_EXACT_M,max_absolute_parity_error=max(x['parity_error'] for x in parity),parity_cases=len(parity)//3,synthetic_cases=len(REGIMES)*len(SEEDS)*len(SOURCE_COUNTS), paid_API_requests=0, paid_API_cost_USD=0, remaining_total_API_budget_USD=2.50)
    (DIR/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print("ALL CHECKS PASSED",flush=True)

if __name__=="__main__": main()
