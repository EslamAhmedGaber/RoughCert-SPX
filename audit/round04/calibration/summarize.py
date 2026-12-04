"""Build reader-facing summaries from primary outputs, including day-level paired estimates."""
from core import *
import pandas as pd
import json

def bootstrap(x):
    x=np.asarray(x); n=len(x)
    if n<5: return np.nan,np.nan
    rng=np.random.default_rng(20261129)
    start=rng.integers(0,n-5+1,(5000,(n+4)//5))
    draws=x[(start[:,:,None]+np.arange(5)).reshape(5000,-1)[:,:n]].mean(axis=1)
    return np.quantile(draws,[.025,.975])

def paired(df):
    return df.pivot(index='date',columns='method',values='rho').eval('ce_adapted-ce_i_only').sort_index()

def summarket():
    rows=[]; scores=[]; months=[]
    for name,file in [('primary','market_fits.csv'),('daily independent','market_precision.csv'),('outer wings','market_fits_wing.csv')]:
        data=pd.read_csv(OUT/file)
        if name in ('primary','outer wings'):
            empirical=pd.read_csv(OUT/'empirical_benchmarks.csv')
            data=pd.concat([data,empirical[empirical.panel==name]],ignore_index=True)
        for key,d in data.groupby(['source','design','n']):
            source,design,n=key
            for method,g in d.groupby('method'):
                total=g.holdouts.sum()
                scores.append(dict(panel=name,source=source,design=design,n=n,method=method,dates=len(g),quotes=total,
                                   mae=np.average(g.mae,weights=g.holdouts),fine_mae=np.average(g.fine_mae,weights=g.holdouts),
                                   inside=g.inside.sum(),fine_inside=g.fine_inside.sum(),boundaries=g.boundary.sum()))
            if design=='benchmark': continue
            delta=paired(d[d.method.isin(['ce_adapted','ce_i_only'])])
            lo,hi=bootstrap(delta.to_numpy())
            rows.append(dict(panel=name,source=source,design=design,n=n,dates=len(delta),mean=delta.mean(),median=delta.median(),
                             negative=(delta<0).sum(),positive=(delta>0).sum(),zero=(delta==0).sum(),lo95=lo,hi95=hi))
            for month,v in delta.groupby(delta.index.str[:7]):
                months.append(dict(panel=name,source=source,month=month,n=n,design=design,dates=len(v),mean=v.mean(),negative=(v<0).sum()))
    frames=[pd.DataFrame(x) for x in [rows,scores,months]]
    for d,name in zip(frames,['market_pairs','market_scores','market_months']):
        d.to_csv(OUT/(name+'.csv'),index=False)
    return frames

def synsummary():
    tables=[]
    for model in ['rss','rb']:
        df=pd.read_csv(OUT/f'{model}_fits.csv')
        for (nr,n,r),g in df.groupby(['reference','n','truth']):
            p=g.pivot(index='rep',columns='method',values='rho')
            delta=p.ce_adapted-p.ce_i_only
            item=dict(model=model,reference=nr,n=n,truth=r,delta=delta.mean(),half95=interval(delta))
            for method,h in g.groupby('method'):
                item[method]=h.rho.mean()
                item[method+'_boundary']=h.boundary.sum()
                item[method+'_ref_mae']=h.ref_mae.mean()
                item[method+'_own_mae']=h.own_mae.mean()
            tables.append(item)
    data=pd.DataFrame(tables); data.to_csv(OUT/'synthetic_pairs.csv',index=False)
    return data

def main():
    syn=synsummary(); pairs,scores,months=summarket()
    refs=pd.read_csv(OUT/'rb_reference.csv')
    diff=refs.pivot(index=['truth','K'],columns='n',values='price').diff(axis=1)[512].abs().max()
    a=json.loads((OUT/'audit.json').read_text())
    hybrid=pd.read_csv(OUT/'rb_hybrid.csv')
    hi=pd.read_csv(OUT/'market_month_start_precision.csv')
    shared=hi.pivot(index=['source','date','design','rep'],columns='method',values='rho')
    delta=(shared.ce_adapted-shared.ce_i_only).rename('delta').reset_index()
    dh=delta.groupby(['source','date','design']).delta.agg(['mean','std','min','max']).reset_index()
    dh.to_csv(OUT/'market_repeatability.csv',index=False)
    rss=syn.query("model=='rss'")
    rb=syn[(syn.model=='rb')&(syn.reference.astype(str)=='512')]
    market=pairs[(pairs.source=='HistoricalData') & (pairs.design!='fresh_fit')]
    market=market[['panel','design','n','dates','negative','mean','lo95','hi95']]
    heat=scores[(scores.source=='HistoricalData')&(scores.panel.isin(['primary','outer wings']))&
                (scores.design.isin(['free_level','benchmark']))][['panel','design','method','dates','quotes','mae','inside','fine_mae']]
    r0=rss[rss.n==16].iloc[0]
    hd=dh[(dh.source=='HistoricalData')&(dh.design=='free_level')]
    def tab(df):return df.to_markdown(index=False,floatfmt='.5f')
    body=f"""# What the SPX calibration experiments establish

## Known correlation

In the rough Stein–Stein experiment, the true correlation was −0.70. At 16 steps, Jensen-J estimated {r0.ce_adapted:.3f} and the energy-conserving update estimated {r0.ce_i_only:.3f}. Jensen looked better when scored by its own engine on three withheld strikes (MAE {r0.ce_adapted_own_mae:.6f} versus {r0.ce_i_only_own_mae:.6f} per unit forward). Repricing the same fitted parameters with the independent Fourier surface reversed that ranking ({r0.ce_adapted_ref_mae:.6f} versus {r0.ce_i_only_ref_mae:.6f}). The paired difference shrank with refinement. Eight independent scrambles per grid underlie these means. The half-width is a pointwise 95% Student interval for the mean paired difference conditional on the numerical reference.

{tab(rss[['n','truth','ce_adapted','ce_i_only','leftpoint','delta','half95']])}

The rough Bergomi results depend on the regime and grid. The comparison below uses the independent 512-step target. The widest 256-to-512 reference change across strikes and truth cells was {diff:.6f}. The independent fresh 512-step realization differed from the original target by as much as {max(v for k,v in a.items() if 'fresh-original' in k):.6f} across these cells. Reference-seed noise matters for absolute recovery. The mean paired differences can be read more precisely than the underlying continuum truth. The zero cell has a one-sided parameter boundary. Multiple engines saturate at −0.97 in the strong negative cell at 16 steps. See the individual boundary flags before interpreting a zero difference.

{tab(rb[['truth','n','ce_adapted','ce_i_only','leftpoint','delta','half95']])}

The published McCrickerd–Pakkanen hybrid implementation (two exact near-field lags) used the same 4,096 paths per fit and independent pseudorandom batches. At true −0.70 the fitted means were {', '.join(f'{v:.3f}' for v in hybrid[hybrid.truth==-.7].groupby('n').rho.mean())} in increasing grid order. Its largest direct-price versus interpolated-profile discrepancy at a fitted value across all cases was {hybrid.max_interpolation_diff.max():.6f}. The archive also contains the joint discrete eta profile, training-price perturbations and disjoint-seed frozen repricing.

## Real SPXW quotes

The primary panel contains 127 consecutive exchange sessions from July through December 2022. Training and scoring use disjoint strikes of the same PM expiry on the same date. There are 1,016 held-out contracts under the primary design. HistoricalData.net supplied the historical EOD series. Cboe supplied the separate 25 August 2023 15:45 ET sample. The historical vendor did not record quote-update timestamps in this period. See the [vendor field definitions](https://historicaldata.net/options.html) and [Cboe sample documentation](https://datashop.cboe.com/option-eod-summary).

Each difference below is fitted rho(Jensen) minus fitted rho(energy-conserving). Negative counts and denominators refer to dates. Intervals use a five-session moving-block bootstrap with 5,000 draws and describe the sampled dates conditional on each simulation design. They omit model and vendor uncertainty. The primary fit pools 2,048 paths and shares simulation draws within maturity. The independent daily fit pools 8,192 paths and varies the scrambles across dates. Its fine repricer uses 16,384 paths on grid 256. The wing-only extrapolation is an exploratory stress with a separate eligibility count.

{tab(market)}

Allowing the initial volatility level to move materially improves market fit. The mean paired rho shift can change sign with the simulation budget when that level is free. Four additional independent 32,768-path fits on the first trading session of each of the six months gave free-level date means ranging from {hd['mean'].min():.5f} to {hd['mean'].max():.5f}. The repeated-fit table preserves the within-date spread. The market data identify sensitivity to the implementation and calibration specification. They cannot identify the true market rho. The same-date empirical IV interpolation benchmark also has access to the local smile, and ordinary holdouts usually sit close to a training strike. The outer-wing test trains in the central 3.5% and scores beyond 4%, where that benchmark extrapolates flat.

{tab(heat)}

MAE is in SPX index points. Inside counts are point estimates falling between bid and ask. Fine MAE uses frozen parameters and a separate energy-conserving engine for the structural methods. For empirical benchmarks it repeats their direct MAE. The historical analysis used one approximately one-month maturity per date. The separate Cboe session, all matched month-level results, independent-seed refits and held-out finite-difference IV slopes are in the output CSVs.

## Editorial interpretation

The current draft tests whether an apparently accurate calibration can hide discretization error. The known-truth rank reversal is its clearest demonstration. Market evidence puts a scale on sensitivity under an explicit choice of nuisance inputs. A universal direction for fitted correlation or superior market pricing is unsupported. Retain the simple smile comparator and both signs of the free-level result when reporting this study. Every market count here concerns point predictions. The paper's existing Arb bounds and conditional bridge envelopes address different estimands.

## Reproduction and traceability

The follow-up [strike-assignment experiment](STRIKE_SPLITS.md) refits the Stein–Stein example on all 35 four-training/three-test partitions and reports both the split averages and the individual-scramble outcomes.

Use the commands in [REPRODUCE.md](REPRODUCE.md). The authoritative numerical tables are in [outputs](outputs). The sample archives and any recoverable quote rows remain in the local market_inputs directory. Download the sample directly from each supplier for an independent rebuild.
"""
    (HERE/'FINDINGS.md').write_text(body,encoding='utf-8')

if __name__=='__main__':
    main()
