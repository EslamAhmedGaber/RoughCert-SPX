"""Matched pricing engines on SPXW, date-level calibration and untouched-strike scoring."""
from core import *
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
import pandas as pd
from time import perf_counter

def pooled(T,n,seed,half,only_energy=False):
    banks=[states('rb',T,n,seed+j,half,only_energy=only_energy) for j in range(2)]
    return {m:join([b[m] for b in banks]) for m in banks[0]}

def record(meta,q,method,n,design,rho,scale,loss,own,refit,seconds):
    fac=meta.D*meta.F
    pred=(own-q.offset.to_numpy())*fac
    fine=(refit-q.offset.to_numpy())*fac
    mid=q.mid.to_numpy(); bid=q.bid.to_numpy(); ask=q.ask.to_numpy()
    return dict(source=meta.source,date=meta.date,method=method,n=n,design=design,rho=rho,
                boundary=(rho==LIMIT or rho==0) if np.isfinite(rho) else False,
                vol_scale=scale,loss=loss,seconds=seconds,holdouts=len(q),mae=np.mean(abs(pred-mid)),
                inside=int(((pred>=bid)&(pred<=ask)).sum()),fine_mae=np.mean(abs(fine-mid)),
                fine_inside=int(((fine>=bid)&(fine<=ask)).sum()),reprice_move=np.mean(abs(fine-pred)))

def run_group(jobs):
    T=jobs[0][0]['T']
    panel=[]
    # Common simulation designs within a maturity; independent evaluation seed families.
    tkey=round(T*365*100)
    fine=pooled(T,128,900000+2*tkey,1024,True)['ce_i_only']
    for n in [16,64]:
        base=1000000+n*10000+2*tkey
        train=pooled(T,n,base,512)
        test=pooled(T,n,base+2000000,512)
        for meta_dict,data in jobs:
            meta=pd.Series(meta_dict)
            df=pd.DataFrame(data)
            tr=df[df.train].sort_values('K'); te=df[~df.train].sort_values('K')
            k=tr.K.to_numpy(); target=tr.target.to_numpy(); w=tr.weight.to_numpy(); kt=te.K.to_numpy()
            scale=meta.vol/.2
            for method in METHODS:
                clock=perf_counter()
                rho,loss,_=fit(train[method],k,target,w,scale)
                def save(design,r,s,l,bank):
                    pred=price(bank,r,kt,s)
                    refined=price(fine,r,kt,s)
                    panel.append(record(meta,te,method,n,design,r,s,l,pred,refined,perf_counter()-clock))
                save('fixed',rho,scale,loss,test[method])
                if n==64:
                    r2,l2,_=fit(test[method],k,target,w,scale)
                    save('fresh_fit',r2,scale,l2,train[method])
                    # Conditional volatility is proportional to scale and QV to scale squared.
                    def residual(x):
                        return (price(train[method],x[0],k,x[1]*scale)-target)*w
                    candidates=[]
                    for init_r in [rho,-.45]:
                        opt=least_squares(residual,[init_r,1.],bounds=([LIMIT,.65],[0,1.6]),ftol=1e-8,xtol=1e-8,gtol=1e-7,max_nfev=60)
                        if opt.success:
                            candidates.append((np.mean(opt.fun**2),opt.x))
                    if not candidates:
                        raise RuntimeError(f"joint optimisation failed on {meta.date}")
                    l,(r,mult)=min(candidates,key=lambda a:a[0])
                    # Normalize numerically active bounds for the boundary count.
                    r=LIMIT if abs(r-LIMIT)<1e-6 else (0. if abs(r)<1e-6 else r)
                    save('free_level',r,scale*mult,l,test[method])
            if n==16:
                for method,v in [('Flat Black',np.repeat(meta.vol,len(kt))),('Interpolated IV',np.interp(np.log(kt),np.log(k),tr.iv))]:
                    pred=bs_call_vec(1.,kt,v*v*T)
                    panel.append(record(meta,te,method,0,'benchmark',np.nan,np.nan,np.nan,pred,pred,np.nan))
    return panel

def main(wing=False):
    suffix='_wing' if wing else ''
    meta=pd.read_csv(OUT/f'sessions{suffix}.csv').query("status=='ok'")
    quotes=pd.read_csv(ROUND/f'market_inputs/prepared/selected_quotes{suffix}.csv')
    qmap={(s,d):g.to_dict('list') for (s,d),g in quotes.groupby(['source','date'])}
    groups=[[(r,qmap[r['source'],r['date']]) for r in g.to_dict('records')] for _,g in meta.groupby('T')]
    with ProcessPoolExecutor(max_workers=min(5,len(groups))) as pool:
        rows=[row for group in pool.map(run_group,sorted(groups,key=len,reverse=True)) for row in group]
    out=pd.DataFrame(rows).sort_values(['source','date','n','method','design'])
    out.to_csv(OUT/f'market_fits{suffix}.csv',index=False)
    print(out.query("design=='fixed'").groupby(['source','n','method'])[['rho','mae','inside']].mean().to_string())
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--wing',action='store_true')
    main(parser.parse_args().wing)
