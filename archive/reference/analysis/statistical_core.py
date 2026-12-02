"""Statistical core functions extracted unchanged from the study analysis.
Raw study records are not included. Inputs must be supplied under appropriate authorization.
The deterministic self-tests use numerical toy arrays, not participant data.
"""
import math
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

def exact_u(x,y):
    """Conditional label permutation, with binomial multiplicities for ties.
    Returns U for x, P=2*min(P(U<=obs),P(U>=obs)), capped at one.
    Doubling midranks makes every state an exact integer.
    """
    x=np.asarray(x);y=np.asarray(y);n=len(x);m=len(y)
    ranks=np.rint(2*stats.rankdata(np.r_[x,y],method='average')).astype(int)
    observed=int(ranks[:n].sum())
    dp={(0,0):1}
    for rank,count in Counter(map(int,ranks)).items():
        nxt=defaultdict(int)
        for (k,s),ways in dp.items():
            for take in range(min(count,n-k)+1):
                nxt[k+take,s+take*rank]+=ways*math.comb(count,take)
        dp=nxt
    dist={s:v for (k,s),v in dp.items() if k==n}
    total=math.comb(n+m,n)
    assert sum(dist.values())==total
    lo=sum(v for s,v in dist.items() if s<=observed)
    hi=sum(v for s,v in dist.items() if s>=observed)
    num=min(total,2*min(lo,hi))
    u=(observed-n*(n+1))/2
    assert abs(u-stats.mannwhitneyu(x,y,method='asymptotic').statistic)<1e-10
    return {'U_A1':u,'U_B1':n*m-u,'p_exact':num/total,
            'exact_numerator':num,'exact_denominator':total,
            'ties':len(set(np.r_[x,y]))<n+m}

def effects(x,y,axis=-1):
    x=np.moveaxis(x,axis,-1);y=np.moveaxis(y,axis,-1)
    diff=x.mean(axis=-1)-y.mean(axis=-1)
    delta=np.mean(np.sign(x[..., :,None]-y[...,None,:]),axis=(-2,-1))
    return np.stack((diff,delta),axis=0)

def self_tests():
    rng=np.random.default_rng(709)
    cases=[([1,1],[1,1]),([4,5,6],[1,2,3]),([1,2,3],[4,5,6]),([1,2,2],[2,3])]
    cases += [(rng.integers(0,5,4),rng.integers(0,5,4)) for _ in range(20)]
    for x,y in cases:
        r=exact_u(x,y);z=np.r_[x,y];n=len(x)
        rank=stats.rankdata(z);obs=rank[:n].sum()
        sums=[sum(rank[list(c)]) for c in combinations(range(len(z)),n)]
        brute=min(1,2*min(sum(s<=obs for s in sums),sum(s>=obs for s in sums))/len(sums))
        assert abs(r['p_exact']-brute)<1e-12
        # Independent reference: SciPy's enumerated label permutation test.
        ref=stats.permutation_test((np.asarray(x),np.asarray(y)),
              lambda a,b: stats.mannwhitneyu(a,b,method='asymptotic').statistic,
              vectorized=False,n_resamples=np.inf,alternative='two-sided').pvalue
        assert abs(r['p_exact']-ref)<1e-12
        assert abs(r['p_exact']-exact_u(y,x)['p_exact'])<1e-12
        assert abs(effects(np.array(x),np.array(y))[1]-(2*r['U_A1']/(len(x)*len(y))-1))<1e-12
    for x,y in [([1,4,7],[2,3,5,6]),([4,5,6],[1,2,3])]:
        assert abs(exact_u(x,y)['p_exact']-stats.mannwhitneyu(x,y,method='exact').pvalue)<1e-12
    p=np.array([.01,.03,.04,.7]); order=np.argsort(p)
    manual=np.empty(len(p));manual[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    assert np.allclose(manual,multipletests(p,method='holm')[1])
    return {'exact_u_bruteforce_and_scipy_cases':len(cases),'no_tie_reference_cases':2,'holm_reference':'passed'}

def descriptive(x):
    q=np.quantile(x,[.25,.5,.75],method='linear')
    return {'n':len(x),'mean':float(np.mean(x)),'sd':float(np.std(x,ddof=1)),
            'q1':float(q[0]),'median':float(q[1]),'q3':float(q[2]),'min':float(min(x)),'max':float(max(x))}

def ancova(records):
    pre=np.array([r['pre'] for r in records]);post=np.array([r['post'] for r in records])
    group=np.array([r['group']=='A1' for r in records],dtype=float)
    X=np.column_stack([np.ones(len(pre)),group,pre-pre.mean()])
    fit=sm.OLS(post,X).fit(cov_type='HC3',use_t=True)
    beta=np.linalg.lstsq(X,post,rcond=None)[0]
    inv=np.linalg.inv(X.T@X); h=np.sum((X@inv)*X,axis=1);e=post-X@beta
    manual=inv@(X.T@(((e/(1-h))**2)[:,None]*X))@inv
    assert np.allclose(fit.params,beta) and np.allclose(fit.cov_params(),manual)
    interaction=sm.OLS(post,np.column_stack([X,group*(pre-pre.mean())])).fit(cov_type='HC3',use_t=True)
    b=float(fit.params[1]);ci=list(map(float,fit.conf_int()[1]));p=float(fit.pvalues[1])
    assert abs(p-2*stats.t.sf(abs(b/fit.bse[1]),fit.df_resid))<1e-12
    return {'formula':'post ~ intercept + I(group=A1) + (pre - pooled_mean_pre)',
       'covariance':'HC3','reference_distribution':'Student t','residual_df':float(fit.df_resid),
       'adjusted_A1_minus_B1':b,'se_HC3':float(fit.bse[1]),'ci95':ci,'p':p,
       'pooled_pre':float(pre.mean()),'common_slope':float(fit.params[2]),
       'interaction_sensitivity':{'coefficient':float(interaction.params[3]),'p':float(interaction.pvalues[3]),'ci95':list(map(float,interaction.conf_int()[3]))},
       'manual_HC3_validation':'passed','role':'exploratory sensitivity, not added to main Holm family'}

def alpha_components(a):
    counts=np.stack([(a==k).sum(axis=1) for k in range(1,6)],axis=-1).astype(float)
    m=counts.sum(axis=-1)
    # Units with <2 observed ratings are not pairable.
    diag=np.eye(5)[None,None,:,:]*counts[:,:,:,None]
    numer=counts[:,:,:,None]*counts[:,:,None,:]-diag
    coinc=np.divide(numer,(m-1)[:,:,None,None],out=np.zeros_like(numer),where=(m>=2)[:,:,None,None])
    return coinc

def alpha_from_coinc(o):
    n=o.sum(axis=-1); total=n.sum(axis=-1)
    mid=np.cumsum(n,axis=-1)-n/2
    distance=(mid[...,None]-mid[...,None,:])**2
    e=(n[...,None]*n[...,None,:]-np.eye(5)*n[...,None])/(total-1)[...,None,None]
    observed=np.sum(o*distance,axis=(-2,-1))
    expected=np.sum(e*distance,axis=(-2,-1))
    return np.divide(expected-observed,expected,out=np.full_like(expected,np.nan),where=expected>0)

def alpha_naive(a):
    """Independent direct pair-distance calculation (not coincidence construction)."""
    result=[]
    for d in range(a.shape[2]):
        lists=[u[np.isfinite(u)].tolist() for u in a[:,:,d]]
        lists=[u for u in lists if len(u)>1]
        flat=np.array([x for u in lists for x in u],dtype=int)
        n=np.array([(flat==k).sum() for k in range(1,6)],float)
        mid=np.cumsum(n)-n/2
        dist=(mid[:,None]-mid[None,:])**2
        obs=sum(sum(dist[int(c)-1,int(k)-1] for j,c in enumerate(u) for l,k in enumerate(u) if j!=l)/(len(u)-1) for u in lists)
        exp=sum(dist[c-1,k-1] for j,c in enumerate(flat) for l,k in enumerate(flat) if j!=l)/(len(flat)-1)
        result.append(1-obs/exp if exp else np.nan)
    return np.array(result)

def kappa_table(table,power=1):
    distance=np.abs(np.arange(5)[:,None]-np.arange(5)[None,:])**power
    prob=table/table.sum()
    expected=prob.sum(axis=1)[:,None]*prob.sum(axis=0)[None,:]
    denominator=np.sum(expected*distance)
    return 1-np.sum(prob*distance)/denominator if denominator else np.nan

if __name__ == "__main__":
    self_tests()
    print("Exact-U enumeration, effect-size identity, and Holm self-tests passed.")
