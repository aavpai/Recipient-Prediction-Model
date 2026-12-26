"""Recovered cohort-state backtest, verified against all 46 archived predictions.
Private research only; all state features are prior-only. Run from app root.
"""
from pathlib import Path
from datetime import date
import numpy as np,pandas as pd,json
from seva_model.io import load_visits_chunked
from seva_model.planning import confirmed_calendar
from seva_model.calendar import load_overrides
from seva_model.config import load_config
from seva_model.features import build_training_panel,FEATURES
from seva_model.total_accuracy import build_total_features,CONTEXT_FEATURES
p=Path('../private_data')
v0=load_visits_chunked(p/'Guest-Visit-Export(data) (11).csv')
v1=load_visits_chunked('../upload/Guest-Visit-Export(data) (12).csv')
v=pd.concat([v0,v1[v1.date==date(2026,12,19)]],ignore_index=True).sort_values(['guest_id','date']).reset_index(drop=True)
cal=confirmed_calendar(v,load_config('config/drive_calendar.yaml'),load_overrides(p/'christmas_calendar_overrides.csv'))
agg=build_total_features(v,cal)
panel=build_training_panel(v,cal).merge(agg[['date',*CONTEXT_FEATURES]],on='date',validate='many_to_one',sort=False)
panel['_order']=np.arange(len(panel))
panel=panel.sort_values(['guest_id','date']).reset_index(drop=True)
g=panel.groupby('guest_id',sort=False)
previous_misses=g.consecutive_core_misses.shift(1)
panel['last6_attended']=g.attended_prev_core.rolling(6,min_periods=1).sum().reset_index(level=0,drop=True).sort_index()
panel['last3_attended']=g.attended_prev_core.rolling(3,min_periods=1).sum().reset_index(level=0,drop=True).sort_index()
panel['prior3_attended']=panel.groupby('guest_id',sort=False).last3_attended.shift(3)
panel['recent_change']=panel.last3_attended-panel.prior3_attended
panel['state']=np.select([
    panel.prior_core_opps<=3,
    panel.attended_prev_core.eq(1)&previous_misses.ge(6),
    panel.consecutive_core_misses.ge(12),
    panel.consecutive_core_misses.ge(6),
    panel.last6_attended.ge(3)
],['recently_observed','reactivated','long_dormant','dormant','consistent'],default='intermittent')
evs=['toy','backpack','thanksgiving','christmas']
panel['event']=np.select([panel[e].eq(1) for e in evs],evs,default='ordinary')
cohort=panel.groupby(['date','drive_position','event','state'],sort=True,observed=True).target.agg(attended='sum',eligible='size').reset_index()
cohort['rate']=cohort.attended/cohort.eligible
def shrink(f,parent,n=3):return (f.rate.sum()+n*parent)/(len(f)+n)
def rate_for(h,state,pos,event):
    st=h[h.state==state]
    if st.empty:return float(h.attended.sum()/h.eligible.sum()) if len(h) else .1
    broad=st.rate.mean()
    posh=st[st.drive_position==pos]
    same=posh[(posh.event=='ordinary') if event=='ordinary' else (posh.event!='ordinary')]
    long=shrink(same,shrink(posh,broad))
    if event!='ordinary': return shrink(same[same.event==event],long)
    return shrink(same.sort_values('date').tail(6),long)
seed=pd.read_csv(p/'christmas_calibration.csv')
ctx=pd.read_csv(p/'total_accuracy_verified/contextual_returner_drives.csv')[['date','actual_returners','contextual_returners']]
raw=pd.read_csv(p/'total_accuracy_verified/total_accuracy_drives.csv')[['date','ridge_active10']]
f=json.loads((p/'christmas_holdout_forecast.json').read_text())
a=json.loads((p/'christmas_holdout_actuals.json').read_text())
ctx=pd.concat([ctx,pd.DataFrame([{'date':a['drive_date'],'actual_returners':a['actual_returners'],'contextual_returners':f['contextual_returners']}])],ignore_index=True)
raw=pd.concat([raw,pd.DataFrame([{'date':a['drive_date'],'ridge_active10':f['direct_total']}])],ignore_index=True)
seed=seed.merge(ctx,on='date',validate='one_to_one').merge(raw,on='date',validate='one_to_one').set_index('date')

records=[]
for ds,r in seed.iterrows():
    d=date.fromisoformat(ds); h=cohort[cohort.date<d]; t=cohort[cohort.date==d]
    ret_dynamic=0.; ret_long=0.
    for item in t.itertuples():
        st=h[h.state==item.state]
        if st.empty: long=float(h.attended.sum()/h.eligible.sum()) if len(h) else .1
        else:
            posh=st[st.drive_position==item.drive_position]; same=posh[(posh.event=='ordinary') if item.event=='ordinary' else (posh.event!='ordinary')]
            long=shrink(same,shrink(posh,st.rate.mean()))
            if item.event!='ordinary':long=shrink(same[same.event==item.event],long)
        ret_long+=item.eligible*long
        ret_dynamic+=item.eligible*rate_for(h,item.state,item.drive_position,item.event)
    pos=int(r.position); seasonal=2*r.contextual_direct_blend-r.ridge_active10-r.contextual_returners
    rec={'date':ds,'pos':pos,'event':t.event.iloc[0],'actual':int(r.actual_total),'actual_returners':int(r.actual_returners)}
    for k,ret in [('state_long',ret_long),('state_dynamic',ret_dynamic),('base',r.contextual_returners),('state_blend',(.5*ret_dynamic+.5*r.contextual_returners))]:
        raw=.5*(ret+seasonal)+.5*r.ridge_active10
        hist=[z for z in records if z['pos']==pos][-6:]
        corrected=max(0.,raw-sum(z[k+'_raw']-z['actual'] for z in hist)/(len(hist)+3))
        rec.update({k+'_return':ret,k+'_raw':raw,k+'_pred':corrected})
    records.append(rec)
t=pd.DataFrame(records)
assert len(t)==46
output=p/'dynamic_household_drive_results.csv'
if output.exists():
    previous=pd.read_csv(output)
    assert t.date.tolist()==previous.date.tolist() and t.event.tolist()==previous.event.tolist()
    for col in t.select_dtypes('number').columns:
        assert np.allclose(t[col],previous[col],rtol=0,atol=1e-9), col
    print('Verified all 46 archived forecasts against recovered implementation.')
else:
    t.to_csv(output,index=False)
    print('Wrote private cohort-state forecasts.')
