"""Verify vendor bytes and construct disjoint training and scoring panels."""
from core import OUT, ROUND, np, bs_call_vec
import hashlib
import json
import io
import zipfile
import pandas as pd
from scipy.optimize import brentq

def iv(call,k,T):
    if call <= max(1-k,0) or call >= 1:
        return np.nan
    return brentq(lambda v: bs_call_vec(1.,k,v*v*T)-call,1e-7,8.)

def select(df,date,source,wing=False):
    meta=dict(source=source,date=date,series_rows=len(df))
    dt=(pd.to_datetime(df.expiration)-pd.Timestamp(date)).dt.days
    dtes=sorted(set(dt[dt.between(21,45)]), key=lambda x:(abs(x-30),x))
    if not dtes:
        return meta,[], "no expiry"
    days=int(dtes[0])
    df=df.loc[dt==days].copy()
    meta.update(expiration=df.expiration.iloc[0],expiry_rows=len(df),days=days)
    rank={k:i for i,k in enumerate(sorted(df.strike.unique()))}
    df['train']=(df.strike.map(rank)%2)==0
    if df.duplicated(['strike','type']).any():
        return meta,[],"duplicate contract"
    df=df[(df.bid>0)&(df.ask>df.bid)&(df.bid_size>0)&(df.ask_size>0)].copy()
    df['mid']=(df.bid+df.ask)/2
    pairs=df[df.train].pivot(index='strike',columns='type',values='mid').dropna()
    if len(pairs)<5:
        return meta,[],"insufficient pairs"
    delta=pairs['call']-pairs['put']
    pivot=delta.abs().idxmin()
    take=np.argsort(abs(pairs.index-pivot),kind='stable')[:15]
    k=pairs.index.to_numpy()[take]
    d=delta.to_numpy()[take]
    D=-np.dot(k-k.mean(),d-d.mean())/np.sum((k-k.mean())**2)
    F=k.mean()+d.mean()/D
    meta.update(F=F,D=D,parity_pairs=len(k),parity_rmse=float(np.sqrt(np.mean((d-D*(F-k))**2))))
    if not (.97<=D<=1.02 and F>0):
        return meta,[],"invalid parity"
    T=(days+(15/1440 if source=='Cboe' else 0))/365
    df['m']=np.log(df.strike/F)
    otm=((df.strike<F)&(df.type=='put'))|((df.strike>=F)&(df.type=='call'))
    df=df[otm&(df.m.abs()<=.07)&((df.ask-df.bid)<=.25*df.mid)].copy()
    meta.update(eligible_train=int(df.train.sum()),eligible_test=int((~df.train).sum()))
    df['K']=df.strike/F
    df['offset']=np.where(df.type=='put',1-df.K,0)
    df['target']=df.mid/(D*F)+df.offset
    df['iv']=[iv(c,k,T) for c,k in zip(df.target,df.K)]
    df=df[np.isfinite(df.iv)].copy()
    parts=[]
    for train in (True,False):
        pool=df[df.train==train].sort_values('strike').copy()
        selected=[]
        if wing:
            pool=pool[pool.m.abs()<=.035] if train else pool[pool.m.abs()>=.04]
            centers=np.linspace(-.032,.032,8) if train else np.r_[np.linspace(-.066,-.042,4),np.linspace(.042,.066,4)]
        else:
            centers=np.linspace(-.06,.06,8)
        for m in centers:
            if pool.empty:
                break
            ix=(pool.m-m).abs().idxmin()
            selected.append(pool.loc[ix])
            pool=pool.drop(ix)
        if len(selected)<5 or min(q.m for q in selected)>=0 or max(q.m for q in selected)<=0:
            return meta,[],"insufficient two-wing support"
        parts.extend(selected)
    # Anchor only to training contracts from the eligible chain.
    near=df[df.train].loc[df[df.train].m.abs().nsmallest(3).index]
    meta.update(T=T,vol=float(near.iv.median()),anchor_count=len(near),selected_train=sum(q.train for q in parts),selected_test=sum(not q.train for q in parts))
    rows=[dict(source=source,date=date,strike=q.strike,K=q.K,train=q.train,mid=q.mid,bid=q.bid,ask=q.ask,
               offset=q.offset,iv=q.iv,target=q.target,weight=D*F/max(.05,(q.ask-q.bid)/2)) for q in parts]
    return meta,rows,"ok"

def main(wing=False):
    rows=[]; dates=[]; provenance=[]
    for source,folder in [('HistoricalData','historicaldata'),('Cboe','cboe_sample')]:
        path=next((ROUND/'market_inputs'/folder).glob('*.zip'))
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        with zipfile.ZipFile(path) as z:
            if source=='HistoricalData':
                manifest=json.loads(z.read('day_by_date/manifest.json'))
                members={'day_by_date/'+m['name']:m['sha256'] for m in manifest['files']}
                assert len(members)==127
            else:
                assert digest=='981be1aafe6970e798d5be42f049e6c5b6e507f01cb1509ab513e9bc2e08da24'
                members={next(p for p in z.namelist() if 'no_cgi' in p):'e45af427934177f944d8fe51a5871f8f1e33c4dbd0d8b7fbf8be238eee3d173c'}
            for member,sha in members.items():
                data=z.read(member)
                assert hashlib.sha256(data).hexdigest()==sha
                if source=='HistoricalData':
                    fields=['contract','underlying','expiration','type','strike','style','quote_date','bid','ask','bid_size','ask_size','settlement_time']
                    df=pd.read_csv(io.BytesIO(data),usecols=fields)
                    df=df[df.underlying.isin(['SPX','SPXW'])&df.contract.str.match(r'^SPXW[0-9]')&(df['style']=='E')&(df.settlement_time=='PM')]
                else:
                    df=pd.read_csv(io.BytesIO(data))
                    df=df[(df.underlying_symbol=='^SPX')&(df.root=='SPXW')].copy()
                    df['type']=df.option_type.map({'C':'call','P':'put'})
                    df.rename(columns={x+'_1545':x for x in ['bid','ask','bid_size','ask_size']},inplace=True)
                if df.empty and source=='HistoricalData':
                    dates.append(dict(source=source,date=member.split('/')[-1][:10],series_rows=0,status='no European PM SPXW rows'))
                    continue
                assert df.quote_date.nunique()==1, (member,len(df),df.quote_date.unique())
                date=df.quote_date.iloc[0]
                if source=='HistoricalData':
                    assert member.endswith(date+'_options.csv')
                meta,selected,status=select(df,date,source,wing)
                dates.append({**meta,'status':status}); rows.extend(selected)
            provenance.append(dict(source=source,archive=str(path.relative_to(ROUND)),sha256=digest,files_verified=len(members)))
    # Raw and recoverable quote derivatives are local working data, excluded from redistribution.
    private=ROUND/'market_inputs'/'prepared'
    private.mkdir(exist_ok=True)
    suffix='_wing' if wing else ''
    pd.DataFrame(rows).to_csv(private/f'selected_quotes{suffix}.csv',index=False)
    pd.DataFrame(dates).to_csv(OUT/f'sessions{suffix}.csv',index=False)
    if not wing:
        (OUT/'sources.json').write_text(json.dumps(provenance,indent=2))
    print(pd.DataFrame(dates).groupby(['source','status']).size().to_string())
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--wing',action='store_true')
    main(parser.parse_args().wing)
