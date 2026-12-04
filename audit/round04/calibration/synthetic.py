"""Known-rho calibration, disjoint scoring scrambles and finite-reference sensitivity."""
from core import *
import argparse
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import PchipInterpolator
import pandas as pd
import json
from time import perf_counter

TRUTHS=[-.7,-.9,0.]
GRIDS=[16,32,64,128]
N_SHIFT=8
ONES=np.ones(len(TRAIN))

def reference_job(n):
    reference=[]
    for rep in range(N_SHIFT):
        bank=states("rb",.25,n,500000+n*40+rep,2048,only_energy=True)["ce_i_only"]
        reference.append(bank)
    return n,reference

def reference():
    ref={}
    # Only reusable sufficient path summaries are stored, never full paths.
    for n in [256,512]:
        n,banks=reference_job(n)
        data=np.array(banks)
        np.savez_compressed(OUT/f"rb_ref_{n}.npz",states=data)
        for truth in TRUTHS:
            rep=np.array([price(b,truth,STRIKES) for b in banks])
            for q,k in enumerate(STRIKES):
                ref[n,truth,k]=(rep[:,q].mean(),interval(rep[:,q]))
    pd.DataFrame([dict(n=n,truth=r,K=k,price=p,half95=ci) for (n,r,k),(p,ci) in ref.items()]).to_csv(OUT/'rb_reference.csv',index=False)

def refcurve():
    tab=pd.read_csv(OUT/'fourier.csv')
    pv=tab[tab.M==96].pivot(index='rho',columns='K',values='price')
    return PchipInterpolator(pv.index,pv.to_numpy(),axis=0)

def task(job):
    model,n=job
    clock=perf_counter(); rows=[]; profile=[]; scores=[]; extra=[]
    if model=="rss":
        truth_ref=json.loads((ROOT/'results/e1_exact_laws.json').read_text())['rough_stein_stein_H010_exact']
        targets={("M192",-.7):np.array(truth_ref["prices"])}
        fourier=refcurve()
    else:
        refs={nref:np.load(OUT/f"rb_ref_{nref}.npz")['states'] for nref in [256,512]}
        flatref={nr:join(b) for nr,b in refs.items()}
        targets={(str(nr),r):price(b,r,STRIKES) for nr,b in flatref.items() for r in TRUTHS}
    for rep in range(N_SHIFT):
        seed=(100000 if model=="rss" else 200000)+n*100+rep
        T=.5 if model=="rss" else .25
        bank=states(model,T,n,seed,2048,check=(model=='rb' and rep==0))
        testbank=states(model,T,n,seed+1000000,2048)
        jointbanks={1.9:bank}
        if model=="rb":
            for eta in [1.5,1.7,2.1,2.3]:
                jointbanks[eta]=states(model,T,n,seed,2048,eta=eta)
        for (reference,truth),target in targets.items():
            for method in METHODS:
                rho,loss,losses=fit(bank[method],STRIKES[TRAIN],target[TRAIN],ONES)
                pred=price(testbank[method],rho,STRIKES[TEST])
                independent=(fourier(rho)[TEST] if model=='rss' else price(flatref[int(reference)],rho,STRIKES[TEST]))
                row=dict(model=model,n=n,rep=rep,seed=seed,reference=reference,truth=truth,method=method,rho=rho,bias=rho-truth,
                         boundary=(rho==LIMIT or rho==0),loss=loss,own_mae=np.mean(abs(pred-target[TEST])),ref_mae=np.mean(abs(independent-target[TEST])))
                rows.append(row)
                for k,tar,own,fine in zip(STRIKES[TEST],target[TEST],pred,independent):
                    scores.append({**{key:row[key] for key in ['model','n','rep','reference','truth','method']},'K':k,'target':tar,'own':own,'refitted_reference_price':fine})
                for rr,ll in zip(np.linspace(LIMIT,0,7),losses):
                    profile.append(dict(model=model,n=n,rep=rep,reference=reference,truth=truth,method=method,rho_grid=rr,loss=ll))
                if model=='rb' and reference=='512' and truth==-.7:
                    candidates=[]
                    for eta,beta in jointbanks.items():
                        v,l,_=fit(beta[method],STRIKES[TRAIN],target[TRAIN],ONES) if eta!=1.9 else (rho,loss,losses)
                        candidates.append((l,eta,v))
                    l,eta,v=min(candidates)
                    extra.append(dict(n=n,rep=rep,method=method,design='free_eta',rho=v,eta=eta,loss=l))
                    noise=np.random.default_rng(800000+rep).uniform(-.00025,.00025,len(TRAIN))
                    v,l,_=fit(bank[method],STRIKES[TRAIN],target[TRAIN]+noise,ONES)
                    extra.append(dict(n=n,rep=rep,method=method,design='noisy_premiums',rho=v,eta=1.9,loss=l))
    print(model,n,'completed in',round(perf_counter()-clock,1),'seconds',flush=True)
    return rows,profile,scores,extra

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['reference','fit','rss','rb']);args=ap.parse_args()
    if args.phase=='reference':
        reference(); return
    models=['rss','rb'] if args.phase=='fit' else [args.phase]
    for model in models:
        with ProcessPoolExecutor(max_workers=3) as pool:
            allrows=list(pool.map(task,[(model,n) for n in GRIDS]))
        for j,name in enumerate(['fits','profiles','holdout','sensitivity']):
            rows=[row for job in allrows for row in job[j]]
            if rows:
                pd.DataFrame(rows).to_csv(OUT/f'{model}_{name}.csv',index=False)
if __name__=='__main__':
    main()
