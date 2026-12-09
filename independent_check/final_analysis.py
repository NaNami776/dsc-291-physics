"""Independent re-implementation of report Steps 1–8, written separately from the main scripts as a cross-check."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import ndtr, xlogy
from scipy.integrate import cumulative_trapezoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS=('A','B','C','Target')
PRIOR=np.array([1350.,770.,0.,0.])
PREC=np.array([1/100**2,1/270**2,0.,0.])

def load(pred,idx):
    p=np.load(pred,allow_pickle=False)
    assert p.shape==(2,35000) and np.isfinite(p).all()
    assert ((p[0]>=0)&(p[0]<=1)&(p[1]>=0)&(p[1]<=3250)).all()
    with np.load(idx,allow_pickle=False) as f: a={k:f[k] for k in KEYS}
    for v in a.values(): assert v.ndim==1 and v.dtype.kind in 'iu' and ((v>=0)&(v<35000)).all()
    allidx=np.concatenate(list(a.values())); assert len(np.unique(allidx))==len(allidx)
    return {k:p[:,v] for k,v in a.items()}

def peak(d,c,t=None,fixed=None):
    edges=np.arange(c-22,c+23,1.)
    y=np.histogram(d[1] if t is None else d[1,d[0]>=t],edges)[0]
    def obj(x):
        mu,sigma=x[2:] if fixed is None else fixed
        q=x[0]*np.diff(ndtr((edges-mu)/sigma))+x[1]
        return np.sum(q-xlogy(y,q))
    b=max(.01,float(np.median(y))); start=[max(1.,y.sum()-b*len(y)),b]; bounds=[(0,None),(1e-9,None)]
    if fixed is None: start+=[c,2.5]; bounds += [(c-5,c+5),(.3,10.)]
    r=minimize(obj,start,bounds=bounds,method='L-BFGS-B',options={'ftol':1e-10,'maxiter':500})
    if not r.success: raise RuntimeError(r.message)
    return r.x

def calibrate(d):
    peaks={k:peak(d[k],c) for k,c in zip('ABC',(1592,2103,2615))}
    def rate(k,c,t):
        v=peaks[k]; return float(peak(d[k],c,t,v[2:])[0]/v[0])
    ts=np.round(np.arange(.05,.976,.025),3); tpr=[rate('A',1592,t) for t in ts]; fpr=[rate('B',2103,t) for t in ts]
    allowed=ts[np.array(tpr)>=.9]; a,b=peaks['A'],peaks['B']; f=(2039-1592)/(2103-1592)
    return dict(peaks={k:v.tolist() for k,v in peaks.items()},thresholds=ts.tolist(),tpr=tpr,fpr=fpr,selected=float(allowed[-1]) if len(allowed) else None,tpr_primary=rate('A',1592,.875),fpr_primary=rate('B',2103,.875),mu=float(2039+(1-f)*(a[2]-1592)+f*(b[2]-2103)),sigma=float(np.sqrt((1-f)*a[3]**2+f*b[3]**2)))

def model(d,cut=.875,eff=.9173,mu=2039.05,sigma=2.91,width=5,pseudo=.05,kind='pass+N'):
    edges=np.arange(0,3250+width,width); h={}; fail={}; eps=[]; p=[]; q=[]
    for k,(s,e) in d.items():
        keep=s>=cut; h[k]=np.histogram(e[keep],edges)[0]; fail[k]=np.histogram(e[~keep],edges)[0]
        if k!='Target':
            eps.append(keep.mean()); a=h[k]+pseudo; b=fail[k]+pseudo; p.append(a/a.sum()); q.append(b/b.sum())
    eps=np.array(eps+[eff]); sig=np.diff(ndtr((edges-mu)/sigma)); sig/=sig.sum(); p.append(sig); q.append(sig)
    M=np.array(p).T*eps; n=h['Target']
    if kind=='pass+N': M=np.vstack([M,1-eps]); n=np.r_[n,fail['Target'].sum()]
    elif kind=='pass+fail': M=np.vstack([M,np.array(q).T*(1-eps)]); n=np.r_[n,fail['Target']]
    elif kind!='pass': raise ValueError(kind)
    return M,n,edges,h,fail,eps

def nlp(x,M,n,prec=PREC):
    mu=np.maximum(M@x,1e-100)
    return float(np.sum(mu-xlogy(n,mu))+.5*np.sum(prec*(x-PRIOR)**2)),M.T@(1-n/mu)+prec*(x-PRIOR)

def fit(M,n,signal=None,prec=PREC):
    start=np.array([1300.,800.,920.,2.]); bounds=[(0,None)]*4
    if signal is not None: start[3]=signal; bounds[3]=(signal,signal)
    r=minimize(nlp,start,args=(M,n,prec),jac=True,bounds=bounds,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-7,'maxls':50})
    if not r.success: raise RuntimeError(r.message)
    return r.x

def posterior(M,n,x=None,prec=PREC,top=24.,step=.1):
    if x is None: x=fit(M,n,prec=prec)
    top=max(top,float(x[3]+20)); grid=np.arange(0,top+step/2,step); B=M[:,:3]; s=M[:,3]; z=np.tile(x[:3],(len(grid),1)); fixed=grid[:,None]*s
    # Vectorized Newton optimization of positive nuisance yields on signal grid.
    for _ in range(40):
        mu=np.maximum(z@B.T+fixed,1e-100); g=(1-n/mu)@B+prec[:3]*(z-PRIOR[:3]); H=np.einsum('gi,ij,ik->gjk',n/mu**2,B,B,optimize=True)+np.diag(prec[:3]); dx=np.linalg.solve(H,g[...,None])[...,0]
        a=np.minimum(1.,np.min(np.where(dx>0,.8*z/np.maximum(dx,1e-100),np.inf),axis=1)); z-=a[:,None]*dx
        if np.max(np.abs(g))<1e-8: break
    else: raise RuntimeError('Nuisance grid did not converge')
    mu=np.maximum(z@B.T+fixed,1e-100); H=np.einsum('gi,ij,ik->gjk',n/mu**2,B,B,optimize=True)+np.diag(prec[:3]); sign,ld=np.linalg.slogdet(H)
    assert np.all(sign>0)
    log=-np.sum(mu-xlogy(n,mu),axis=1)-.5*np.sum(prec[:3]*(z-PRIOR[:3])**2,axis=1)-.5*ld
    den=np.exp(log-log.max()); cdf=cumulative_trapezoid(den,grid,initial=0.); norm=cdf[-1]; den/=norm; cdf/=norm
    if den[-1]>1e-5: return posterior(M,n,x,prec,top=2*top,step=step)
    return grid,den,np.interp([.16,.5,.84,.9,.95],cdf,grid)

def summarize(M,n,prec=PREC):
    x=fit(M,n,prec=prec); g,p,q=posterior(M,n,x,prec)
    return dict(map=x.tolist(),q16=float(q[0]),median=float(q[1]),q84=float(q[2]),ul90=float(q[3]),ul95=float(q[4]),mean=float(np.trapezoid(g*p,g)))

def mcmc(M,n,x,steps=150000):
    rng=np.random.default_rng(291); mu=np.maximum(M@x,1e-100); H=M.T@((n/mu**2)[:,None]*M)+np.diag(PREC); L=np.linalg.cholesky(np.linalg.inv(H))*1.1
    cur=x.copy(); val=nlp(cur,M,n)[0]; chain=np.empty((steps,4)); accept=0
    for i in range(steps):
        prop=cur+L@rng.normal(size=4)
        if np.all(prop>=0):
            v=nlp(prop,M,n)[0]
            if np.log(rng.random())<val-v: cur=prop; val=v; accept+=1
        chain[i]=cur
    c=chain[min(20000,steps//5):]; return dict(acceptance=accept/steps,posterior_sd=c.std(axis=0).tolist(),signal_quantiles=np.quantile(c[:,3],[.16,.5,.84,.9,.95]).tolist(),correlations=np.corrcoef(c.T).tolist())

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--predictions',default='final_project_predictions.npy'); p.add_argument('--indices',default='final_cohort_indices.npz'); p.add_argument('--out',default='reproduction_results'); p.add_argument('--toys',type=int,default=300); p.add_argument('--injections',type=int,default=150); p.add_argument('--mcmc-steps',type=int,default=150000); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if min(a.toys,a.injections)<1 or a.mcmc_steps<1000: raise ValueError('Invalid run sizes')
    d=load(a.predictions,a.indices); cal=calibrate(d); M,n,edges,h,fail,eps=model(d); x=fit(M,n); grid,den,q=posterior(M,n,x); primary=summarize(M,n)
    null=fit(M,n,signal=0); q0=max(0.,2*(nlp(null,M,n)[0]-nlp(x,M,n)[0])); threshold=lambda s:2*(nlp(fit(M,n,signal=s),M,n)[0]-nlp(x,M,n)[0])-1.64
    primary.update(local_z=float(np.sqrt(q0)),profile_ul90=float(brentq(threshold,x[3],40)),pass_counts={k:int(v.sum()) for k,v in h.items()},acceptances=eps.tolist())
    print('Primary',primary,flush=True); print('Calibration',{k:v for k,v in cal.items() if k not in ('thresholds','tpr','fpr')},flush=True)
    rng=np.random.default_rng(291); limits=[summarize(M,rng.poisson(M@null))['ul90'] for _ in range(a.toys)]; sens=np.quantile(limits,[.16,.5,.84]); print('Sensitivity',sens,flush=True)
    result=dict(method='Independent reconstruction, fixed primary inputs from report',calibration=cal,primary=primary,sensitivity=dict(toys=a.toys,seed=291,q16_median_q84=sens.tolist(),asimov_ul90=summarize(M,M@null)['ul90'],limits=limits),mcmc=mcmc(M,n,x,a.mcmc_steps))
    variants={'pass':{'kind':'pass'},'pass+fail':{'kind':'pass+fail'},'10_keV':{'width':10},'pseudo_0.01':{'pseudo':.01},'pseudo_0.20':{'pseudo':.2},'sigma_2.5':{'sigma':2.5},'sigma_3.3':{'sigma':3.3},'mu_minus':{'mu':2038.55},'mu_plus':{'mu':2039.55},'eff_0.89':{'eff':.89},'eff_0.94':{'eff':.94}}
    for t in (.8,.9):
        v=cal['peaks']['A']; variants[f'cut_{t}']=dict(cut=t,eff=float(peak(d['A'],1592,t,v[2:])[0]/v[0]))
    result['robustness']={k:summarize(*model(d,**v)[:2]) for k,v in variants.items()}; pp=PREC.copy(); pp[1]*=4; result['robustness']['half_B_prior_width']=summarize(M,n,pp)
    # Parametric injection toys: injected signal mean (Poisson), not exact-N draws.
    r=np.random.default_rng(292); inj={}
    for s in (0,1,2,3,5,8,12):
        truth=np.r_[null[:3],s]; rows=[summarize(M,r.poisson(M@truth)) for _ in range(a.injections)]; maps=np.array([v['map'][3] for v in rows]); inj[str(s)]=dict(mean_map=float(maps.mean()),bias=float(maps.mean()-s),rmse=float(np.sqrt(np.mean((maps-s)**2))),coverage=float(np.mean([v['ul90']>=s for v in rows])))
        print('Injection',s,inj[str(s)],flush=True)
    result['injection_parametric']=inj; expected=M@x; result['poisson_deviance']=float(2*np.sum(xlogy(n,n/np.maximum(expected,1e-100))-n+expected)); result['limitations']=['Cross-check only: peak bootstrap, split-template injection toys and template-resampling GOF are done in the main scripts, not here.','Independent toy generator differs from step6_fit.py / sync_inference.py.','Midterm training not rerun; stored outputs retained.']
    (out/'results.json').write_text(json.dumps(result,indent=2)); centers=(edges[:-1]+edges[1:])/2
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,k in zip(axs.flat,KEYS):
        ax.stairs(h[k]+fail[k],edges,label='before'); ax.stairs(h[k],edges,label='pass'); ax.set(title=k,xlabel='keV',ylabel='Events / 5 keV',yscale='log'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'spectra.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(cal['thresholds'],cal['tpr'],label='DEP'); ax.plot(cal['thresholds'],cal['fpr'],label='SEP'); ax.axvline(.875,ls='--'); ax.legend(); ax.set(xlabel='Score threshold',ylabel='Peak area ratio'); fig.savefig(out/'calibration_scan.png'); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4)); comp=M[:len(centers)]*x
    for ax in axs:
        ax.step(centers,h['Target'],where='mid',label='Target',color='black'); ax.step(centers,comp.sum(1),where='mid',label='Total')
        for j,k in enumerate(('A','B','C','Signal')): ax.step(centers,comp[:,j],where='mid',label=k)
        ax.legend(fontsize=8); ax.set(xlabel='keV',ylabel='Events / 5 keV')
    axs[1].set_xlim(2000,2080); axs[1].set_ylim(0,6); fig.tight_layout(); fig.savefig(out/'fit.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(grid,den); ax.set(xlabel='Pre-cut signal yield',ylabel='Posterior density'); fig.savefig(out/'posterior.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(limits,bins=25); ax.axvline(sens[1],color='black',label='Median'); ax.legend(); ax.set(xlabel='90% credible upper limit',ylabel='Toys'); fig.savefig(out/'sensitivity.png'); plt.close(fig)
    print('Wrote',out,flush=True)

if __name__=='__main__': main()
