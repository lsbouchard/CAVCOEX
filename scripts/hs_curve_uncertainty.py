"""Stratified whole-curve jackknife and structural sensitivities for Fig. 3.

Radiuses from one host trajectory are never resampled independently. Each
delete-batch fit preserves equal weight of the trajectories in a size group.
Re-fit histogram variances, size pooling, canonical correction, crystal
extrapolation, dilute-vacancy calibration, and both anchored shape fits.
The stability of the selected (central-data) size-extrapolation mask is tested
separately; EOS and fit assumptions are not randomized or called MC error.
"""
import json
import numpy as np

def reanalyze(h, groups, sizes, vac, vac_big, out):
    R=vac[0]['R']; one=np.argmin(abs(R-1)); keep=(R>=.5)&(R<=1+1e-9); join=R<=h.JOIN
    delta=h.fluid_ensemble_coefficient(R)[0]; tiny=1e-150
    F=lambda n:('fluid',n)
    S=lambda n:('solid',n)
    V=lambda n:('vacancy',n)
    banks={**{F(n):v for n,v in groups.items()}, **{S(n):v for n,v in sizes.items()}, V(255):vac, V(499):vac_big}
    def stats(b):return (b.mean(0),np.mean(b*b,axis=0),len(b))
    base={k:[stats(z['blocks']) for z in rs] for k,rs in banks.items()}
    def group(x):
        n=len(x); mu=np.mean([j[0] for j in x],axis=0); second=np.mean([j[1] for j in x],axis=0)
        # Kish effective block count accounts for unequal replicate lengths after deletion.
        ne=n*n/sum(1/j[2] for j in x)
        return mu,np.sqrt(np.maximum(second-mu**2,0)/(ne-1))
    Ns=np.array(sorted(sizes)); probes=np.array([sum(int(np.load(h.D('data',r['file']))['probes_per_block'])*len(r['blocks']) for r in sizes[i]) for i in Ns])
    good=np.all(np.array([group(base[S(n)])[0] for n in Ns])*probes[:,None]>=400,axis=0)&(R>=.5)
    def evaluate(db,lo=.88,hi=.99,order=3,fs=1.,vn=255,anchor='fit',extrap=True):
        ff=[group(db[F(n)]) for n in sorted(groups)]
        pp=np.array([p for p,s in ff]); w=np.array([np.where(p>0.,1/np.maximum(s/np.maximum(p,tiny),1e-6)**2,0.) for p,s in ff])
        lfdata=(w*(np.log(np.maximum(pp,tiny))+fs*delta/np.array(sorted(groups))[:,None])).sum(0)/np.maximum(w.sum(0),1e-30)
        lfshape=h.anchored_fit(R,np.exp(lfdata),np.minimum(np.sqrt(w.sum(0)),1000.),h.SF,h.LNPF1,lo,hi,order)
        lf=np.where(join,lfdata,h.cubic(lfshape,h.SF,R))
        ss=[group(db[S(n)]) for n in Ns]; P=np.array([z[0] for z in ss]); E=np.array([z[1] for z in ss]); bulk=P[0].copy()
        if extrap:
            # Analytic weighted least-squares intercept vs 1/N.
            x=1/Ns[:,None]; wg=(P[:,good]/np.maximum(E[:,good],tiny))**2; wg/=wg.sum(0)
            xm=(wg*x).sum(0); l=np.log(np.maximum(P[:,good],tiny))
            bulk[good]=np.exp((wg*l).sum(0)-xm*(wg*(x-xm)*l).sum(0)/(wg*(x-xm)**2).sum(0))
        p1=group(db[V(vn)])[0]; ex=p1-P[list(Ns).index(vn+1)]
        cs=h.anchored_fit(R,np.maximum(ex,tiny),np.sqrt(np.maximum(ex,1e-12)/ex.max()),h.SS,
                          None if anchor=='fit' else np.log(ex[one]),lo,hi,order)
        c=np.exp(h.LNPS1-cs[0]) if anchor=='fit' else np.exp(h.LNPS1)/ex[one]
        ls=np.where(join,np.log(np.maximum(bulk+c*np.maximum(ex,0),tiny)),h.cubic((h.LNPS1,*cs[1:]),h.SS,R))
        a=lf-ls
        coef=[(lfshape[2]-cs[2])/6,(lfshape[1]-cs[1])/2,h.SF-h.SS,h.A_ONE]
        roots=[1+float(v.real) for v in np.roots(coef) if abs(v.imag)<1e-10 and h.JOIN-1<v.real<0]
        if not roots:raise ValueError('No near-endpoint fitted root')
        peak=np.argmax(np.where(keep,a,-np.inf))
        # Histogram-only check in vacancy-dominated region. Ratios are normalized
        # to their own observed endpoints, with equal run weights after correcting
        # the finite-N fluid. Unknown common probability scale cancels.
        ratio_f=np.mean([v[0]/v[0][one]*np.exp(fs*(delta-delta[one])/n)
                         for n in sorted(groups) for v in db[F(n)]],axis=0)
        unfitted=h.A_ONE+np.log(np.maximum(ratio_f,tiny))-np.log(np.maximum(ex/ex[one],tiny))
        return np.r_[lf,ls,a,unfitted,a[peak],R[peak],max(roots),c/(vn+1)]
    obs=evaluate(base); nr=len(R)
    def named(v):
        return {k:float(w) for k,w in zip(['maximum','radius_at_grid_maximum','fitted_root','vacancy_fraction'],v[-4:])}
    def jk(v):
        a=np.asarray(v); return (len(a)-1)*a.var(axis=0)
    total=np.zeros_like(obs)
    metadata={}
    for key,series in banks.items():
        if key==V(499):continue  # separate size sensitivity, not part of nominal fit
        # Each time-block variance is summed over statistically independent runs;
        # each group uses the largest estimate across coarse batch choices and
        # an independent-run delete-one jackknife if replicate runs exist.
        var=[]
        for m in [4,5,10]:
            byrun=[]
            for i,z in enumerate(series):
                b=z['blocks'];assert len(b)%m==0
                vv=[]
                for j in range(m):
                    drop=np.array_split(np.arange(len(b)),m)[j]; new=base[key].copy()
                    new[i]=stats(np.delete(b,drop,axis=0));vv.append(evaluate({**base,key:new}))
                byrun.append(jk(vv))
            var.append(np.sum(byrun,axis=0))
        if len(series)>1:
            vv=[evaluate({**base,key:base[key][:i]+base[key][i+1:]}) for i in range(len(series))]
            var.append(jk(vv))
        chosen=np.max(var,axis=0);total+=chosen
        metadata[str(key)]=named(np.sqrt(chosen))
    se=np.sqrt(total)
    alt={'nominal':named(obs)}
    for lo,hi,k in [(.90,.99,3),(.86,.99,3),(.88,.98,3),(.92,.99,2),(.94,.99,2)]:
        alt[f'window {lo} to {hi}, degree {k}']=named(evaluate(base,lo,hi,k))
    for n in (255,499):
        for anchor in ('direct','fit'):
            alt[f'{n+1} sites, {anchor} vacancy calibration']=named(evaluate(base,vn=n,anchor=anchor))
    for fs in (0.,.8,1.2):
        alt[f'fluid correction scale {fs}']=named(evaluate(base,fs=fs))
    alt['no perfect-crystal size extrapolation']=named(evaluate(base,extrap=False))
    # Endpoint constants fixed in these SEs; numerical roundoff is not physical uncertainty.
    for k in range(4):se[k*nr+one]=0.
    probes={}
    for rad in (.80,.95,.97,.98,.985,.99):
        j=np.argmin(abs(R-rad)); probes[str(rad)]={'fitted_a':float(obs[2*nr+j]),'sampling_SE':float(se[2*nr+j])}
        if rad>=.95:probes[str(rad)].update(histogram_ratio_a=float(obs[3*nr+j]),histogram_ratio_SE=float(se[3*nr+j]))
    with open(out,'w') as f:json.dump(dict(estimate=named(obs),conditional_sampling_SE=named(se),variations=alt,
        stratum_contributions_to_sampling_SE=metadata,selected_radii=probes,
        interval_meaning='Pointwise sampling SE conditional on EOS, anchor slopes, and the chosen representation. Variations are sensitivity analyses, not confidence limits.'),f,indent=2,allow_nan=False)
    return obs,se,alt
