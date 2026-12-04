"""Exploratory published same-model hybrid baseline; actual repository implementation."""
from core import *
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from src.competitors import price_mp2018_hybrid
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

def job(ids):
    n,rep=ids
    seed=10000000+n*1000+rep*10
    nodes=np.unique(np.round(np.r_[np.linspace(-.95,0.,20),LIMIT],5))
    def evaluate(rho,base):
        res=price_mp2018_hybrid(.1,.25,1.9,rho,lambda s:np.full_like(s,.04),STRIKES,n=n,kappa=2,n_batches=4,n_half=512,base_seed=base)
        return np.array(res['price_mean'])
    surface=PchipInterpolator(nodes,np.stack([evaluate(r,seed) for r in nodes]),axis=0)
    ref=join(np.load(OUT/'rb_ref_512.npz')['states'])
    rows=[]
    for truth in [-.9,-.7,0.]:
        target=price(ref,truth,STRIKES)
        def loss(r):
            return np.mean((surface(r)[TRAIN]-target[TRAIN])**2)
        # Search each coarse interval; verify the interpolated result with a direct call.
        opts=[(loss(x),x) for x in [LIMIT,0.]]
        for lo,hi in zip(nodes[:-1],nodes[1:]):
            if hi-lo>1e-10:
                opt=minimize_scalar(loss,bounds=(lo,hi),method='bounded')
                opts.append((opt.fun,opt.x))
        _,interpolated=min(opts)
        ix=np.searchsorted(nodes,interpolated)
        lo,hi=nodes[max(0,ix-2)],nodes[min(len(nodes)-1,ix+1)]
        def direct_loss(r):
            return np.mean((evaluate(r,seed)[TRAIN]-target[TRAIN])**2)
        exact=minimize_scalar(direct_loss,bounds=(lo,hi),method='bounded',options={'xatol':.0001})
        l,r=min([(exact.fun,exact.x)]+[(direct_loss(x),x) for x in [LIMIT,0.,interpolated]])
        direct=evaluate(r,seed)
        own=evaluate(r,seed+1000000)
        fine=price(ref,r,STRIKES)
        rows.append(dict(n=n,rep=rep,truth=truth,rho=r,seed=seed,loss=l,boundary=r==0 or r==LIMIT,
                         max_interpolation_diff=np.max(abs(surface(r)-direct)),own_mae=np.mean(abs(own[TEST]-target[TEST])),
                         ref_mae=np.mean(abs(fine[TEST]-target[TEST]))))
    return rows

def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for batch in pool.map(job,[(n,rep) for n in [16,32,64,128] for rep in range(8)]) for r in batch]
    pd.DataFrame(rows).to_csv(OUT/'rb_hybrid.csv',index=False)
if __name__=='__main__':
    main()
