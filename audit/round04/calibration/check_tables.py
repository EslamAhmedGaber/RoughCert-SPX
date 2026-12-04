"""Verify numerical manuscript table cells directly against the saved experiment summaries."""
from core import *
import pandas as pd
import re

def main():
    paper=(ROUND/'paper_draft/manuscript/sections/05b_calibration.tex').read_text(encoding='utf8')
    rss=pd.read_csv(OUT/'synthetic_pairs.csv').query("model=='rss'").sort_values('n')
    for r in rss.itertuples():
        match=re.search(rf'^{r.n} *&(.+?)\\\\',paper,re.M)
        assert match
        nums=re.findall(r'[-+]?\d+\.\d+',match[1])
        assert nums==[f'{x:.3f}' for x in [r.ce_adapted,r.ce_i_only,r.leftpoint,r.delta,r.half95]],(r.n,nums)
    market=pd.read_csv(OUT/'market_scores.csv').query("source=='HistoricalData'")
    labels={'Jensen leverage':'ce_adapted','Energy-conserving leverage':'ce_i_only','Left-point':'leftpoint',
            'Flat Black volatility':'Flat Black','Linear IV, flat beyond endpoints':'Interpolated IV',
            'Linear IV, endpoint slope beyond endpoints':'Linear wing slopes','Fitted quadratic IV':'Quadratic IV'}
    for label,method in labels.items():
        match=re.search('^'+re.escape(label)+r' & (.+?)\\\\',paper,re.M)
        assert match
        design='free_level' if method in METHODS else 'benchmark'
        vals=market[(market.method==method)&(market.design==design)].set_index('panel').mae
        assert re.findall(r'\d+\.\d+',match[1])==[f'{vals[k]:.3f}' for k in ['primary','outer wings']],label
    for suff in ['','_wing']:
        sess=pd.read_csv(OUT/f'sessions{suff}.csv').query("source=='HistoricalData' and status=='ok'")
        q=pd.read_csv(ROUND/f'market_inputs/prepared/selected_quotes{suff}.csv')
        assert not q.duplicated(['date','source','strike']).any()
        if suff:
            assert (abs(np.log(q[q.train].K))<=.035+1e-10).all()
            assert (abs(np.log(q[~q.train].K))>=.04-1e-10).all()
        assert f"{len(sess)} / {int(sess.selected_test.sum()):,}" in paper
    sim=pd.read_csv(OUT/'market_precision.csv')
    assert len(sim)==128*6 and sim.groupby(['source','date','n','method','design']).size().eq(1).all()
    monthly=pd.read_csv(OUT/'market_month_start_precision.csv')
    assert monthly.date.nunique()==7 and len(monthly)==7*4*4
    assert pd.read_csv(OUT/'rb_hybrid.csv').shape[0]==96
    print('Passed: every printed numerical cell in both new manuscript tables; sample counts; disjoint wing strikes; precision cohorts; published baseline.')
if __name__=='__main__':
    main()
