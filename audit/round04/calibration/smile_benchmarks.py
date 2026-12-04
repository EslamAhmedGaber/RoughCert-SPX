"""Additional empirical smile benchmarks under the official primary and wing splits."""
from core import *
from market import record
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
import pandas as pd

def main():
    out=[]
    for panel,suffix in [('primary',''),('outer wings','_wing')]:
        q=pd.read_csv(ROUND/f'market_inputs/prepared/selected_quotes{suffix}.csv')
        meta=pd.read_csv(OUT/f'sessions{suffix}.csv').query("status=='ok'").set_index(['source','date'])
        for (source,date),g in q.groupby(['source','date']):
            info=meta.loc[(source,date)].copy()
            info['source']=source; info['date']=date
            tr=g[g.train].sort_values('K'); te=g[~g.train].sort_values('K')
            k=tr.K.to_numpy(); kt=te.K.to_numpy(); T=info['T']
            # Log strike is rescaled solely for numerical conditioning.
            m=np.log(k)/.05; mt=np.log(kt)/.05
            line=interp1d(m,tr.iv,bounds_error=False,fill_value='extrapolate')
            def residual(theta):
                vols=np.clip(np.polynomial.polynomial.polyval(m,theta),.01,3.)
                return (bs_call_vec(1.,k,T*vols**2)-tr.target.to_numpy())*tr.weight.to_numpy()
            opt=least_squares(residual,[tr.iv.median(),0,0],max_nfev=100)
            assert opt.success
            for method,v in [('Linear wing slopes',line(mt)),('Quadratic IV',np.polynomial.polynomial.polyval(mt,opt.x))]:
                v=np.clip(v,.01,3.)
                pred=bs_call_vec(1.,kt,T*v*v)
                row=record(info,te,method,0,'benchmark',np.nan,np.nan,np.nan,pred,pred,np.nan)
                out.append(dict(panel=panel,**row))
    pd.DataFrame(out).to_csv(OUT/'empirical_benchmarks.csv',index=False)
if __name__=='__main__':
    main()
