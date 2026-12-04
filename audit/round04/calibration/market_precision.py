"""Post-primary robustness: independent daily randomizations, larger path budgets and frozen fits."""
from market import *
from market_inputs import iv
from functools import lru_cache
from datetime import date
@lru_cache(maxsize=5)
def high_reference(T):
    n=256
    seed=7000000+20*round(T*365*100)
    return join([states("rb",T,n,seed+i,1024,only_energy=True)['ce_i_only'] for i in range(8)])

def day(job):
    info,data,rep=job; meta=pd.Series(info)
    q=pd.DataFrame(data)
    tr=q[q.train].sort_values('K'); te=q[~q.train].sort_values('K')
    k=tr.K.to_numpy(); target=tr.target.to_numpy(); w=tr.weight.to_numpy(); kt=te.K.to_numpy()
    T=meta['T']; scale=meta.vol/.2
    minus=int(np.where(kt<1)[0][-1]); plus=int(np.where(kt>1)[0][0])
    dx=np.log(kt[plus]/kt[minus])
    observed_skew=(te.iv.to_numpy()[plus]-te.iv.to_numpy()[minus])/dx
    ref=high_reference(T)
    rows=[]
    daynum=date.fromisoformat(meta.date).toordinal()-date(2022,1,1).toordinal()
    for n in ([16,64] if rep is None else [64]):
        seed=4000000+daynum*32+(8 if n==64 else 0) if rep is None else 16000000+daynum*128+rep*16
        count,half=(4,1024) if rep is None else (8,2048)
        banks=[states('rb',T,n,seed+i,half) for i in range(count)]
        for method in ['ce_i_only','ce_adapted']:
            b=join([x[method] for x in banks])
            start=perf_counter()
            rho,loss,_=fit(b,k,target,w,scale)
            fits=[('fixed',rho,scale,loss)]
            if n==64:
                def residual(x):
                    return (price(b,x[0],k,x[1]*scale)-target)*w
                opts=[least_squares(residual,[x,1.],bounds=([LIMIT,.65],[0,1.6]),ftol=1e-8,xtol=1e-8,gtol=1e-7,max_nfev=60) for x in [rho,-.45]]
                opts=[x for x in opts if x.success]
                if not opts:
                    raise RuntimeError(meta.date)
                opt=min(opts,key=lambda x:x.cost)
                fits.append(('free_level',opt.x[0],opt.x[1]*scale,np.mean(opt.fun**2)))
            for design,r,s,l in fits:
                fine=price(ref,r,kt,s)
                own=price(b,r,kt,s)
                out=record(meta,te,method,n,design,r,s,l,own,fine,perf_counter()-start)
                ivm=iv(fine[minus],kt[minus],T); ivp=iv(fine[plus],kt[plus],T)
                out.update(observed_skew=observed_skew,reference_skew=(ivp-ivm)/dx,seed=seed,rep=rep)
                rows.append(out)
    return rows

def main(month_starts=False):
    meta=pd.read_csv(OUT/'sessions.csv').query("status=='ok'")
    q=pd.read_csv(ROUND/'market_inputs/prepared/selected_quotes.csv')
    groups={k:v.to_dict('list') for k,v in q.groupby(['source','date'])}
    if month_starts:
        meta=meta.sort_values('date').groupby([meta.source,meta.date.str[:7]]).head(1)
    jobs=[(r,groups[r['source'],r['date']],rep) for r in meta.to_dict('records') for rep in (range(4) if month_starts else [None])]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[r for batch in pool.map(day,jobs) for r in batch]
    name='market_month_start_precision.csv' if month_starts else 'market_precision.csv'
    pd.DataFrame(rows).to_csv(OUT/name,index=False)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--month-starts',action='store_true')
    main(parser.parse_args().month_starts)
