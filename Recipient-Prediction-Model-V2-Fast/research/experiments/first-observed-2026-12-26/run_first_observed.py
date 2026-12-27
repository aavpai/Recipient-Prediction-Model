"""Research only: first-observed household forecasting on fixed Seva dates.
Run from app root, with existing private sibling inputs. No production writes.
Settings fixed before examining candidate performance; no tuning grid.
"""
from pathlib import Path
from datetime import date
import numpy as np,pandas as pd,json
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from seva_model.io import load_visits_chunked
from seva_model.planning import confirmed_calendar
from seva_model.calendar import load_overrides
from seva_model.config import load_config
from seva_model.total_accuracy import build_total_features
from seva_model.new_recipients import add_new_recipient_features,fit_new_recipient_model,DRIVE_FEATURES
P=Path('../private_data'); OUT=P/'first_observed';OUT.mkdir(exist_ok=True)
MODELS=['seasonal_reference','legacy_ridge','seasonal_recent','growth_seasonal','poisson','equal_new_blend']
WARMUP=6; POISSON_ALPHA=10.; SHRINK=.5; GROWTH_BOUNDS=(.5,1.5)
FIELDS=['second_drive','toy','backpack','thanksgiving','christmas','month_sin','month_cos','gap_days','log_first_seen90','log_new_same_position_mean_6','log_seasonal']

def periods(t):
 return [('2025',t[t.date.str.startswith('2025')]),('2026',t[t.date.str.startswith('2026')]),('H1_2026',t[t.date.ge('2026-01-01')&t.date.lt('2026-07-01')]),('H2_2026',t[t.date.ge('2026-07-01')]),('pooled',t),('ordinary',t[t.event.eq('ordinary')]),('special',t[t.event.ne('ordinary')])]

def metrics(frame):
 out=[]
 for (context,model),g in frame.groupby(['context','model'],sort=False):
  for period,t in periods(g):
   n=t.new_pred-t.new_actual;e=t.total_pred-t.actual
   out.append(dict(context=context,model=model,period=period,n=len(t),new_mae=n.abs().mean(),new_rmse=np.sqrt((n*n).mean()),new_bias=n.mean(),total_mae=e.abs().mean(),total_rmse=np.sqrt((e*e).mean()),total_bias=e.mean(),within30=int((e.abs()<=30).sum())))
 return pd.DataFrame(out)

def intervals(frame):
 rng=np.random.default_rng(20261226); out=[]
 for context,g in frame.groupby('context',sort=False):
  for measure,act in [('new_pred','new_actual'),('total_pred','actual')]:
   if measure=='new_pred' and context!='no_economics':continue
   g=g.copy();g['abs_error']=(g[measure]-g[act]).abs();w=g.pivot(index='date',columns='model',values='abs_error')
   for period,t in [('pooled',w),('2026',w[w.index.str.startswith('2026')])]:
    month=t.index.str[:7];blocks=[np.where(month==m)[0] for m in month.unique()];sel=rng.integers(0,len(blocks),(10000,len(blocks)));ns=np.array([len(ix) for ix in blocks]);
    for model in MODELS[1:]:
     delta=(t[model]-t['seasonal_reference']).to_numpy();sums=np.array([delta[ix].sum() for ix in blocks]);dist=sums[sel].sum(1)/ns[sel].sum(1)
     out.append(dict(context=context,measure=measure,model=model,period=period,n=len(t),delta_mae=delta.mean(),ci_low=np.quantile(dist,.025),ci_high=np.quantile(dist,.975)))
 return pd.DataFrame(out)

def main():
 v0=load_visits_chunked(P/'Guest-Visit-Export(data) (11).csv');v1=load_visits_chunked('../upload/Guest-Visit-Export(data) (12).csv')
 v=pd.concat([v0,v1[v1.date==date(2026,12,19)]],ignore_index=True).sort_values(['guest_id','date']).reset_index(drop=True)
 cal=confirmed_calendar(v,load_config('config/drive_calendar.yaml'),load_overrides(P/'christmas_calendar_overrides.csv'))
 agg=add_new_recipient_features(build_total_features(v,cal)).sort_values('date').reset_index(drop=True);assert len(agg)==80
 for i,r in agg.iterrows():
  hist=agg.iloc[:i];same=hist[hist.position==r.position];year=same[same.date.map(lambda d:d.year==r.date.year-1 and d.month==r.date.month)]
  if i==0:continue
  # Verify feature generator uses only earlier labelled rows, not present-day attendance.
  if len(same):assert np.isclose(r.new_same_position_mean_6,same.new_recipients.tail(6).mean())
  if len(year):assert len(year)==1 and r.new_same_month_last_year==year.new_recipients.iloc[0]
  if i>=1:assert r.new_lag_1==hist.new_recipients.iloc[-1]
  if len(year): seasonal=float(year.new_recipients.iloc[0])
  elif len(same):seasonal=float(same.new_recipients.tail(6).mean())
  else:seasonal=float(hist.new_recipients.mean())
  agg.loc[i,'seasonal_new']=seasonal
  growth=1.
  if len(year) and year.first_seen90.iloc[0]>0 and r.first_seen90>0:
   growth=float(np.clip(r.first_seen90/year.first_seen90.iloc[0],*GROWTH_BOUNDS))**SHRINK
  agg.loc[i,'growth_seasonal']=seasonal*growth
  recent=float(same.new_recipients.tail(6).median()) if len(same) else float(hist.new_recipients.median())
  agg.loc[i,'seasonal_recent']=.5*seasonal+.5*recent
 agg['log_first_seen90']=np.log1p(agg.first_seen90);agg['log_new_same_position_mean_6']=np.log1p(agg.new_same_position_mean_6);agg['log_seasonal']=np.log1p(agg.seasonal_new)
 seed=pd.read_csv(P/'dynamic_household_drive_results.csv').sort_values('date').reset_index(drop=True)
 ctx=pd.read_csv(P/'total_accuracy_verified/contextual_returner_drives.csv')[['date','contextual_returners']];direct=pd.read_csv(P/'total_accuracy_verified/total_accuracy_drives.csv')[['date','ridge_active10']]
 f=json.loads((P/'christmas_holdout_forecast.json').read_text());ctx=pd.concat([ctx,pd.DataFrame([{'date':f['drive_date'],'contextual_returners':f['contextual_returners']}])],ignore_index=True);direct=pd.concat([direct,pd.DataFrame([{'date':f['drive_date'],'ridge_active10':f['direct_total']}])],ignore_index=True)
 archived=pd.read_csv(P/'christmas_calibration.csv').merge(ctx,on='date',validate='one_to_one').merge(direct,on='date',validate='one_to_one');archived['seasonal_new']=2*archived.contextual_direct_blend-archived.ridge_active10-archived.contextual_returners
 archived=archived.set_index('date');econ={b:pd.read_csv(P/'economic_sources'/f'backtest_drives_extra{b}.csv').sort_values('date').reset_index(drop=True) for b in (0,30)}
 for b,t in econ.items(): assert t.date.equals(seed.date) and t.actual_total.equals(seed.actual) and t.position.equals(seed.pos)
 dates=agg.date.astype(str);refits=[]
 for r in seed.itertuples():
  i=int(agg.index[dates.eq(r.date)][0]);t=agg.iloc[[i]];row=t.iloc[0];thr=agg.iloc[:i];train=thr.iloc[WARMUP:];assert len(train)>=12 and max(train.date)<row.date
  assert row.actual_total==r.actual and row.actual_returners==r.actual_returners and row.position==r.pos and row.new_recipients==r.actual-r.actual_returners
  reference=float(row.seasonal_new);assert abs(reference-archived.loc[r.date,'seasonal_new'])<1e-8,(r.date,reference,archived.loc[r.date,'seasonal_new'])
  old=fit_new_recipient_model(thr); ridge=max(0.,float(old.predict(t[DRIVE_FEATURES])[0]))
  m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),PoissonRegressor(alpha=POISSON_ALPHA,max_iter=1000,tol=1e-8));m.fit(train[FIELDS],train.new_recipients);assert m[-1].n_iter_<m[-1].max_iter
  p=float(m.predict(t[FIELDS])[0]);c=float(row.seasonal_recent);g=float(row.growth_seasonal);b=(p+c+g)/3
  refits.append(dict(date=r.date,seasonal_reference=reference,legacy_ridge=ridge,seasonal_recent=c,growth_seasonal=g,poisson=p,equal_new_blend=b))
 preds=pd.DataFrame(refits);records=[]
 for context,raw_base,expect in [('no_economics',seed.state_dynamic_raw,seed.state_dynamic_pred),('unemployment_release',econ[0].dynamic_unemployment_raw,econ[0].dynamic_unemployment),('unemployment_plus30',econ[30].dynamic_unemployment_raw,econ[30].dynamic_unemployment)]:
  history={m:[] for m in MODELS}
  for i,r in enumerate(seed.itertuples()):
   x=preds.iloc[i];assert x.date==r.date
   for m in MODELS:
    nv=float(x[m]);raw=float(raw_base.iloc[i])+.5*(nv-x.seasonal_reference);past=[h['raw']-h['actual'] for h in history[m] if h['pos']==r.pos][-6:];total=max(0.,raw-sum(past)/(len(past)+3));
    if m=='seasonal_reference':assert abs(total-expect.iloc[i])<1e-8
    rec=dict(context=context,model=m,date=r.date,event=r.event,pos=r.pos,actual=r.actual,new_actual=r.actual-r.actual_returners,new_pred=nv,raw=raw,total_pred=total);records.append(rec);history[m].append(rec)
 d=pd.DataFrame(records);assert len(d)==3*len(MODELS)*46;assert np.isfinite(d[['new_pred','total_pred']]).all().all()
 d.to_csv(OUT/'private_drive_predictions.csv',index=False);mt=metrics(d);mt.to_csv(OUT/'aggregate_metrics.csv',index=False);ci=intervals(d);ci.to_csv(OUT/'paired_mae_intervals.csv',index=False)
 print('PASS 80 core drives, 46 evaluation dates; independent actuals, prior features, baseline forecasts and all 3 reference totals reconciled.')
 print('First-observed MAE:');print(mt[mt.context.eq('no_economics')].pivot(index='model',columns='period',values='new_mae').round(3).to_string())
 for context in mt.context.unique():
  print('\nTotal MAE:',context);print(mt[mt.context.eq(context)].pivot(index='model',columns='period',values='total_mae').round(3).to_string())
 print('\nPaired intervals (minus reference):');print(ci[ci.period.eq('pooled')].round(3).to_string(index=False))
if __name__=='__main__':main()
