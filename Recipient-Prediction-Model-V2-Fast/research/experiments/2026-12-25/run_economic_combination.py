"""Seva operational (not poverty-research) candidate backtests, aggregate outputs only.
Use release-date-aware historical features and fixed ridge regularization.
All scores use 2025/2026 chronological evaluation (not a fresh untouched holdout).
Run from Recipient-Prediction-Model-V2-Fast directory.
"""
from pathlib import Path
from datetime import date
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from seva_model.io import load_visits_chunked
from seva_model.planning import confirmed_calendar
from seva_model.calendar import load_overrides
from seva_model.config import load_config
from seva_model.total_accuracy import build_total_features,ACTIVE_FEATURES,_ridge_forecast
p=Path('../private_data'); s=p/'economic_sources'; out=p/'economic_combination'; out.mkdir(exist_ok=True)
x=pd.read_csv(s/'orange_monthly_economics.csv',parse_dates=['month']+[k+'_release' for k in ['households','persons','benefits','applications','unemployment','churn']]).set_index('month')
annual=pd.read_csv(s/'orange_food_insecurity_annual.csv',parse_dates=['release'])
# Values must have been released before drive, excluding same-day releases.
# For rates using multiple series, use the latest COMMON released month.
def avail(c,d,extra_days=0):
 return x.loc[(x[c+'_release']+pd.Timedelta(days=extra_days)<d)&x[c].notna(),c]
def latest(z):return (z.iloc[-1],z.index[-1]) if len(z) else (np.nan,pd.NaT)
def econ(d,extra_days=0):
 d=pd.Timestamp(d); out={}
 for k in ['households','persons','benefits','applications','unemployment','churn']:
  y=avail(k,d,extra_days); val,mo=latest(y);out[k]=val;out[k+'_month']=mo
  if k in ('households','applications'):
   prior=mo-pd.DateOffset(months=3) if pd.notna(mo) else pd.NaT
   out[k+'_change3']=val/y.loc[prior]-1 if prior in y.index and y.loc[prior]>0 else np.nan
 common=pd.concat([avail('benefits',d,extra_days),avail('households',d,extra_days)],axis=1,join='inner').dropna()
 out['benefit_per_household'],out['benefit_per_household_month']=latest(common.benefits/common.households)
 a=annual[annual.release+pd.Timedelta(days=extra_days)<d]
 out['food_insecurity']=a.rate.iloc[-1] if len(a) else np.nan
 out['food_insecurity_year']=a.year.iloc[-1] if len(a) else np.nan
 return out
v0=load_visits_chunked(p/'Guest-Visit-Export(data) (11).csv')
v1=load_visits_chunked('../upload/Guest-Visit-Export(data) (12).csv')
v=pd.concat([v0,v1[v1.date==date(2026,12,19)]],ignore_index=True).sort_values(['guest_id','date']).reset_index(drop=True)
cal=confirmed_calendar(v,load_config('config/drive_calendar.yaml'),load_overrides(p/'christmas_calendar_overrides.csv'))
agg=build_total_features(v,cal).sort_values('date').reset_index(drop=True)
assert len(agg)==80
seed=pd.read_csv(p/'dynamic_household_drive_results.csv').rename(columns={'actual':'actual_total','pos':'position'})
f=pd.read_json(p/'christmas_holdout_forecast.json',typ='series')
direct=pd.read_csv(p/'total_accuracy_verified/total_accuracy_drives.csv')[['date','ridge_active10']]
direct=pd.concat([direct,pd.DataFrame([{'date':f['drive_date'],'ridge_active10':f['direct_total']}])],ignore_index=True)
seed=seed.merge(direct,on='date',validate='one_to_one')
groups={
 # Primary: participation measured as number of households.
 # Secondary: number of recipients, or 3-month household change.
 'households':['households'],
 'persons':['persons'],
 'household_change':['households_change3'],
 'unemployment':['unemployment'],
 'unemployment_households':['unemployment','households'],
 'unemployment_persons':['unemployment','persons'],
 'unemployment_household_change':['unemployment','households_change3'],
}
def run(extra_days):
 panel=pd.concat([agg,pd.DataFrame([econ(d,extra_days) for d in agg.date])],axis=1)
 panel['ds']=panel.date.astype(str)
 fseed=seed.set_index('date')
 records=[]
 for i,r in panel.iterrows():
  if r.ds not in fseed.index:continue
  train=panel.iloc[6:i];test=panel.iloc[[i]]
  b=fseed.loc[r.ds]
  assert r.actual_total==b.actual_total and r.position==b.position
  dp0=_ridge_forecast(train,test,ACTIVE_FEATURES,10)
  past=[q for q in records if q['position']==r.position][-6:]
  def corrected(raw,name):
   # Recompute same-position correction using only already observed candidate errors.
   return max(0.,raw-sum(q[name+'_raw']-q['actual_total'] for q in past)/(len(past)+3))
  rec={'date':r.ds,'position':int(r.position),'actual_total':int(r.actual_total),'direct_refit':dp0,'direct_original':b.ridge_active10,
       'incumbent':b.base_pred,'dynamic_original':b.state_dynamic_pred}
  for name,fields in groups.items():
   dpc=_ridge_forecast(train,test,ACTIVE_FEATURES+fields,10)
   # only modify direct branch; the returning and new guest models are unchanged.
   for kind,raw0 in [('dynamic',b.state_dynamic_raw),('incumbent',b.base_raw)]:
    key=kind+'_'+name
    raw=raw0+.5*(dpc-dp0)
    rec[key+'_raw']=raw;rec[key]=corrected(raw,key)
   rec['direct_'+name]=dpc
  for kind,raw0 in [('dynamic',b.state_dynamic_raw),('incumbent',b.base_raw)]:
   key=kind+'_no_change'; rec[key+'_raw']=raw0;rec[key]=corrected(raw0,key)
  records.append(rec)
 r=pd.DataFrame(records)
 assert len(r)==46
 # Regression tests for unchanged prior run and matching forecast dates/actuals.
 old=pd.read_csv(s/f'backtest_drives_extra{extra_days}.csv')
 assert r.date.equals(old.date) and r.actual_total.equals(old.actual_total)
 for c in ['incumbent','dynamic_original','dynamic_unemployment','dynamic_households','dynamic_persons','dynamic_household_change','direct_refit']:
  assert np.allclose(r[c],old[c],atol=1e-8), c
 for k in ['dynamic','incumbent']:
  original=r['dynamic_original' if k=='dynamic' else 'incumbent']
  assert np.allclose(r[k+'_no_change'],original,atol=.001), (k,np.max(abs(r[k+'_no_change']-original)))
 audit=panel.loc[panel.ds.isin(fseed.index),['ds']+[c for c in panel.columns if c in sum(groups.values(),[]) or c.endswith('_month') or c=='food_insecurity_year']].copy()
 audit.to_csv(out/f'drive_features_extra{extra_days}.csv',index=False)
 # residual correction is an alternative approach; fit only prior out-of-sample errors.
 # use an intercept shrinkage and center slopes in each training fold, compare to a
 # matched bias-only control. Minimum prior 8 predictions; fixed alpha 15, cap ±60.
 z=r.merge(audit,left_on='date',right_on='ds',validate='one_to_one')
 for base in ['dynamic_original','incumbent']:
  for name,fields in {'bias_only':[],**groups}.items():
   preds=[]
   for i in range(len(z)):
    y=z.actual_total.iloc[:i]-z[base].iloc[:i]
    adjustment=0.
    if i>=8:
     bias=float(y.sum()/(i+6))
     adjustment=bias
     if fields:
      tr=z[fields].iloc[:i];te=z[fields].iloc[[i]]
      # centered prior-only feature scaling, ridge fit with intercept disabled
      m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=15,fit_intercept=False))
      m.fit(tr,y-y.mean())
      adjustment+=float(m.predict(te)[0])
     adjustment=float(np.clip(adjustment,-60,60))
    preds.append(max(0.,z[base].iloc[i]+adjustment))
   r['resid_'+base+'_'+name]=preds
 r.to_csv(out/f'backtest_drives_extra{extra_days}.csv',index=False)
 metrics=[]
 for c in r.columns:
  if c in ['date','actual_total','position','direct_original'] or c.endswith('_raw'):continue
  for period,t in [('2025',r[r.date.str.startswith('2025')]),('2026',r[r.date.str.startswith('2026')]),('pooled',r),('H2_2026',r[r.date.ge('2026-07-01')])]:
   e=t[c]-t.actual_total
   metrics.append({'model':c,'period':period,'n':len(t),'mae':e.abs().mean(),'rmse':np.sqrt((e**2).mean()),'bias':e.mean(),'within30':(e.abs()<=30).sum()})
 mt=pd.DataFrame(metrics)
 mt.to_csv(out/f'backtest_metrics_extra{extra_days}.csv',index=False)
 tab=mt.pivot(index='model',columns='period',values='mae')
 print('Extra publication buffer days:',extra_days,flush=True)
 print('First eval-date feature values:',audit.iloc[0].to_dict(),flush=True)
 print('Missing forecast feature counts:',audit.isna().sum().to_dict(),flush=True)
 print(tab.loc[[n for n in tab.index if not n.startswith('direct_')]].sort_values('pooled').round(2).to_string(),flush=True)
 print('Max direct refit difference',abs(r.direct_refit-r.direct_original).max(),flush=True)
 return mt
run(0);run(30)
