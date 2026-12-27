"""Fixed, prior-only special-drive calibration experiment. Never deploy from this script.
Needs first_observed/private_drive_predictions.csv from preceding experiment.
"""
from pathlib import Path
import numpy as np,pandas as pd
P=Path('../private_data');OUT=P/'special_pooling';OUT.mkdir(exist_ok=True)
MODELS=['reference','pooled_special','event_shrink_only','hierarchical_event']
SPECIAL_PRIOR=4.;EVENT_PRIOR=3.
def correction(prior,event,method):
    if event=='ordinary' or method=='reference':return 0.
    h=[r for r in prior if r['event']!='ordinary']; specific=[r for r in h if r['event']==event]
    # Errors are actual minus immutable, already calibrated reference, not current labels.
    shared=sum(r['actual']-r['reference'] for r in h)/(len(h)+SPECIAL_PRIOR)
    if method=='pooled_special':return shared
    if method=='event_shrink_only':shared=0.
    return (sum(r['actual']-r['reference'] for r in specific)+EVENT_PRIOR*shared)/(len(specific)+EVENT_PRIOR)

def main():
    d=pd.read_csv(P/'first_observed/private_drive_predictions.csv');d=d[d.model.eq('growth_seasonal')].sort_values('date');results=[]
    for context,t in d.groupby('context',sort=False):
        hist=[];assert len(t)==46 and t.date.is_unique
        for r in t.itertuples():
            assert all(h['date']<r.date for h in hist)
            ref=dict(date=r.date,event=r.event,pos=r.pos,actual=r.actual,reference=r.total_pred)
            for model in MODELS:
                extra=correction(hist,r.event,model);forecast=max(0.,r.total_pred+extra)
                if r.event=='ordinary':assert forecast==r.total_pred
                results.append(dict(context=context,model=model,**ref,pred=forecast,adjustment=extra))
            hist.append(ref)
    d=pd.DataFrame(results);d['abs_error']=(d.pred-d.actual).abs();assert len(d)==3*4*46
    metrics=[];intervals=[];rng=np.random.default_rng(20261226)
    for (context,model),s in d.groupby(['context','model'],sort=False):
        for period,t in [('2025',s[s.date.str.startswith('2025')]),('2026',s[s.date.str.startswith('2026')]),('H2_2026',s[s.date.ge('2026-07-01')]),('pooled',s),('ordinary',s[s.event.eq('ordinary')]),('special',s[s.event.ne('ordinary')])]:
            e=t.pred-t.actual;metrics.append(dict(context=context,model=model,period=period,n=len(t),mae=e.abs().mean(),rmse=np.sqrt((e*e).mean()),bias=e.mean(),within30=int((e.abs()<=30).sum())))
    for context,s in d.groupby('context',sort=False):
        for period,t in [('pooled',s),('special',s[s.event.ne('ordinary')]),('2026',s[s.date.str.startswith('2026')])]:
            w=t.pivot(index='date',columns='model',values='abs_error');month=w.index.str[:7];groups=[np.where(month==x)[0] for x in month.unique()];sel=rng.integers(0,len(groups),(10000,len(groups)));ns=np.array([len(x) for x in groups]);
            for model in MODELS[1:]:
                delta=(w[model]-w.reference).to_numpy();sums=np.array([delta[x].sum() for x in groups]);dist=sums[sel].sum(1)/ns[sel].sum(1);intervals.append(dict(context=context,model=model,period=period,n=len(delta),delta_mae=delta.mean(),ci_low=np.quantile(dist,.025),ci_high=np.quantile(dist,.975)))
    m=pd.DataFrame(metrics);i=pd.DataFrame(intervals);m.to_csv(OUT/'aggregate_metrics.csv',index=False);i.to_csv(OUT/'paired_mae_intervals.csv',index=False);d.to_csv(OUT/'private_drive_predictions.csv',index=False)
    print('PASS: same 46 chronological forecasts in all contexts; unaltered ordinary drives; no current/future errors used.')
    for c,t in m.groupby('context',sort=False):print(c);print(t.pivot(index='model',columns='period',values='mae').round(3).to_string())
    print(i[i.period.eq('pooled')].round(3).to_string(index=False))
if __name__=='__main__':main()
