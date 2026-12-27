"""Private research experiment, not production. All state features are prior-only."""
from pathlib import Path
from datetime import date
import numpy as np,pandas as pd,json,time
from sklearn.ensemble import HistGradientBoostingClassifier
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
hazards=[]
for d,t in cohort.groupby('date',sort=True):
    h=cohort[cohort.date<d]
    for r in t.itertuples():
        hazards.append({'date':d,'state':r.state,'dynamic_state_rate':rate_for(h,r.state,r.drive_position,r.event)})
hazards=pd.DataFrame(hazards)
panel=panel.merge(hazards,on=['date','state'],validate='many_to_one').sort_values('_order').reset_index(drop=True)
assert panel.dynamic_state_rate.between(0,1).all()
statecols=[]
for k in ['consistent','intermittent','recently_observed','reactivated','dormant','long_dormant']:
    col='state_'+k;panel[col]=panel.state.eq(k).astype('int8');statecols.append(col)
assert panel[statecols].sum(axis=1).eq(1).all()
features=FEATURES+CONTEXT_FEATURES+['last6_attended','last3_attended','recent_change','dynamic_state_rate']+statecols
seed=pd.read_csv(p/'christmas_calibration.csv')
ctx=pd.read_csv(p/'total_accuracy_verified/contextual_returner_drives.csv')[['date','actual_returners','contextual_returners']]
raw=pd.read_csv(p/'total_accuracy_verified/total_accuracy_drives.csv')[['date','ridge_active10']]
f=json.loads((p/'christmas_holdout_forecast.json').read_text())
a=json.loads((p/'christmas_holdout_actuals.json').read_text())
ctx=pd.concat([ctx,pd.DataFrame([{'date':a['drive_date'],'actual_returners':a['actual_returners'],'contextual_returners':f['contextual_returners']}])],ignore_index=True)
raw=pd.concat([raw,pd.DataFrame([{'date':a['drive_date'],'ridge_active10':f['direct_total']}])],ignore_index=True)
seed=seed.merge(ctx,on='date',validate='one_to_one').merge(raw,on='date',validate='one_to_one').set_index('date')
x=panel[features].to_numpy(dtype=float); y=panel.target.to_numpy(dtype=int); dates=np.array(panel.date)
records=[]
print('Prepared prior-only state features:',len(panel),'observations',len(features),'features',flush=True)
for i, ds in enumerate(seed.index,1):
    d=date.fromisoformat(ds)
    train=dates<d; test=dates==d
    r=seed.loc[ds]; assert y[test].sum()==r.actual_returners
    m=HistGradientBoostingClassifier(learning_rate=.06,max_iter=250,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=3.,random_state=42)
    st=time.monotonic();m.fit(x[train],y[train]);ret=float(m.predict_proba(x[test])[:,1].sum())
    pos=int(r.position)
    seasonal=2*r.contextual_direct_blend-r.ridge_active10-r.contextual_returners
    rawf=.5*(ret+seasonal)+.5*r.ridge_active10
    hist=[z for z in records if z['position']==pos][-6:]
    corrected=max(0.,rawf-sum(z['dynamic_hgb_raw']-z['actual_total'] for z in hist)/(len(hist)+3))
    records.append({'date':ds,'position':pos,'actual_total':int(r.actual_total),'actual_returners':int(r.actual_returners),'base_return':float(r.contextual_returners),'base_pred':float(r.contextual_blend_position_bias),'dynamic_hgb_return':ret,'dynamic_hgb_raw':rawf,'dynamic_hgb_pred':corrected})
    print(f'{i}/46 {ds} fitted in {time.monotonic()-st:.1f}s',flush=True)
assert len(records)==46
t=pd.DataFrame(records)
t.to_csv(p/'dynamic_hgb_drive_results.csv',index=False)
for name in ['base','dynamic_hgb']:
    for part,d in [('2025',t[t.date.str.startswith('2025')]),('2026',t[t.date.str.startswith('2026')]),('H1 2026',t[t.date.str.startswith('2026')&t.date.str[5:7].astype(int).le(6)]),('H2 2026',t[t.date.str.startswith('2026')&t.date.str[5:7].astype(int).gt(6)]),('pooled',t)]:
        e=d[name+'_pred']-d.actual_total; re=d[name+'_return']-d.actual_returners
        print(name,part,len(d),'returnMAE',round(re.abs().mean(),3),'totalMAE',round(e.abs().mean(),3),'RMSE',round(np.sqrt((e**2).mean()),3),'bias',round(e.mean(),3),'within30',int((e.abs()<=30).sum()),flush=True)
print('HIGH-ERROR DRIVES',t[t.date.isin(['2026-08-08','2026-08-22','2026-10-24','2026-12-19'])][['date','actual_total','base_pred','dynamic_hgb_pred']].round(2).to_string(index=False),flush=True)
