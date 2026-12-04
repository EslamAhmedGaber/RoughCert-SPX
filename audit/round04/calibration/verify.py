"""Checks independent of the calibration optimizers. Write a machine-readable audit."""
from core import *
from src.exact_laws import price_rss_single_level
from scipy.interpolate import PchipInterpolator
import pandas as pd
import json
import flint, scipy
from platform import python_version
from hashlib import sha256
from synthetic import refcurve

def main():
    audit={}
    for method in METHODS:
        n=16; seed=12000000; r=-.73; half=256; T=.5
        cs=[]; fs=[]
        for rep in range(4):
            i,a,j,b=states('rss',T,n,seed+rep,half)[method]
            f=np.exp(r*j-.5*r*r*a)
            call=bs_call_vec(f[:,None],STRIKES[None,:],(i-r*r*b)[:,None])
            cs.append(call);fs.append(f)
        rebuilt=engine._apply_crossfit_cv(np.asarray(cs),None,None,np.asarray(fs)).mean(axis=0)
        expected=price_rss_single_level(grid(T,n),.2,.25,r,STRIKES,method,n_shifts=4,n_half=half,base_seed=seed)
        err=float(np.max(abs(rebuilt-expected['prices'])))
        assert err<2e-13
        audit[f"RSS reproduction {method}"]=err
    states('rb',.25,16,13000000,512,check=True)
    archive=json.loads((ROOT/'results/e1_exact_laws.json').read_text())['rough_stein_stein_H010_exact']
    four=pd.read_csv(OUT/'fourier.csv')
    hi=four.query('M==192 and rho==-.7').sort_values('K')
    err=float(max(abs(hi.price.to_numpy()-archive['prices']))); assert err<2e-7
    audit['M192 independent inversion max deviation from archive']=err
    audit['M128 vs M192 archive maximum difference']=archive['max_refinement_price_diff']
    cf=refcurve()
    m128=four.query('M==128').pivot(index='rho',columns='K',values='price')
    audit['M96 scoring interpolant versus M128 at check nodes max']=float(np.max(abs(cf(m128.index)-m128.to_numpy())))
    # A separate fine simulation sets a floor on the precision of frozen-rho scores.
    banks=[states('rb',.25,512,14000000+j,2048,only_energy=True)['ce_i_only'] for j in range(8)]
    fresh=join(banks)
    orig=join(np.load(OUT/'rb_ref_512.npz')['states'])
    archive_e4=json.loads((ROOT/'results/e4_benchmarks.json').read_text())['regime_A']['ref_bridge']
    common=np.intersect1d(STRIKES,archive_e4['strikes'])
    archive_px=dict(zip(archive_e4['strikes'],archive_e4['finest_price_mean']))
    audit['RB fresh n512 max difference from original E4 common strikes at rho=-.90']=float(max(abs(price(fresh,-.9,common)-[archive_px[k] for k in common])))
    rb=pd.read_csv(OUT/'rb_fits.csv').query('reference==512').copy()
    for truth in rb.truth.unique():
        audit[f'RB n512 max fresh-original target difference rho={truth}']=float(max(abs(price(fresh,truth,STRIKES)-price(orig,truth,STRIKES))))
    rb['fresh_ref_mae']=[np.mean(abs(price(fresh,r.rho,STRIKES[TEST])-price(orig,r.truth,STRIKES[TEST]))) for r in rb.itertuples()]
    rb[['n','rep','method','truth','rho','fresh_ref_mae']].to_csv(OUT/'rb_fresh_repricing.csv',index=False)
    d=pd.read_csv(OUT/'sessions.csv')
    h=d[d.source=='HistoricalData']
    expected=pd.bdate_range('2022-07-01','2022-12-30').difference(pd.DatetimeIndex(['2022-07-04','2022-09-05','2022-11-24','2022-12-26']))
    assert np.array_equal(np.sort(h.date),expected.strftime('%Y-%m-%d').to_numpy())
    assert d.status.eq('ok').all() and len(h)==127
    q=pd.read_csv(ROUND/'market_inputs/prepared/selected_quotes.csv')
    assert not q.duplicated(['source','date','strike']).any()
    for row in d.itertuples():
        tmp=q[(q.source==row.source)&(q.date==row.date)]
        assert len(tmp[tmp.train])==row.selected_train and len(tmp[~tmp.train])==row.selected_test
        np.testing.assert_allclose((tmp.target-tmp.offset)*row.D*row.F,tmp.mid,atol=1e-9)
        assert tmp.K.min()<1<tmp.K.max()
    market=pd.read_csv(OUT/'market_fits.csv')
    assert len(market)==len(d)*14 and not market.duplicated(['source','date','method','n','design']).any()
    assert market.inside.between(0,market.holdouts).all() and market.fine_inside.between(0,market.holdouts).all()
    for label,count in [('rss',96),('rb',576)]:
        f=pd.read_csv(OUT/f'{label}_fits.csv')
        assert len(f)==count and f.rho.between(LIMIT-1e-10,1e-10).all()
        assert np.isfinite(f.select_dtypes('number')).all().all()
    audit['market valid sessions']=len(h);audit['market historical heldout contracts']=int(h.selected_test.sum())
    audit['versions']=dict(python=python_version(),numpy=np.__version__,scipy=scipy.__version__,flint=flint.__version__,pandas=pd.__version__)
    audit['protocol_sha256']=sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
if __name__=='__main__':
    main()
