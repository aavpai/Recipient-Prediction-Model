"""Pre-specified, research-only three-way Seva forecasting refinement test.
Run from the app root with private data from prior experiments. Never commit
per-drive predictions, recipient histories or fitted models. No production writes.
"""
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from seva_model.io import load_visits_chunked
from seva_model.planning import confirmed_calendar
from seva_model.calendar import load_overrides
from seva_model.config import load_config
from seva_model.features import build_training_panel

# Fixed design BEFORE observing results; no grid search or outcome-based selection.
BAYES_PRIOR_OPPS=12.0  # one equivalent year of opportunities in a given drive position
ENGAGEMENT_HALF_LIFE=6.0  # core drive opportunities (about three months)
BIAS_HALF_LIFE=6.0  # evaluated core drives
BIAS_PRIOR_WEIGHT=3.0
LOGIT_C=0.1  # L2 regularization; each historical drive has total weight 100
DRIVE_WEIGHT=100.0
MIX=0.5  # equal-weight Bayesian/continuous engagement return estimates
MODEL_NAMES=['reference','adaptive_bias','bayesian','exponential_engagement','combined']
P=Path('../private_data')
OUT=P/'household_refinements'; OUT.mkdir(exist_ok=True)

def shrink(f,parent,n=3):
    return (f.rate.sum()+n*parent)/(len(f)+n)

def rate_for(h,state,pos,event):
    st=h[h.state==state]
    if st.empty:
        return float(h.attended.sum()/h.eligible.sum()) if len(h) else .1
    broad=st.rate.mean()
    posh=st[st.drive_position==pos]
    same=posh[(posh.event=='ordinary') if event=='ordinary' else (posh.event!='ordinary')]
    long=shrink(same,shrink(posh,broad))
    if event!='ordinary':
        return shrink(same[same.event==event],long)
    return shrink(same.sort_values('date').tail(6),long)

def fixed_bias(raw,history,pos):
    errors=[row['raw']-row['actual'] for row in history if row['pos']==pos][-6:]
    return max(0.,raw-sum(errors)/(len(errors)+BIAS_PRIOR_WEIGHT))

def adaptive_bias(raw,history,pos):
    if not history:return max(0.,raw)
    errors=np.array([r['raw']-r['actual'] for r in history]); positions=np.array([r['pos'] for r in history])
    weights=2**(-np.arange(len(history)-1,-1,-1)/BIAS_HALF_LIFE)
    global_bias=np.dot(weights,errors)/(weights.sum()+BIAS_PRIOR_WEIGHT)
    same=positions==pos
    # Shrink position-specific exponentially decayed residuals to global bias.
    correction=(np.dot(weights[same],errors[same])+BIAS_PRIOR_WEIGHT*global_bias)/(weights[same].sum()+BIAS_PRIOR_WEIGHT)
    return max(0., raw-correction)

def summarize(d):
    rows=[]
    for (context,model),g in d.groupby(['context','model'],sort=False):
        for period,s in [('2025',g[g.date.str.startswith('2025')]),('2026',g[g.date.str.startswith('2026')]),('H1_2026',g[g.date.ge('2026-01-01')&g.date.lt('2026-07-01')]),('H2_2026',g[g.date.ge('2026-07-01')]),('pooled',g),('ordinary',g[g.event=='ordinary']),('special',g[g.event!='ordinary'])]:
            e=s.pred-s.actual; re=s.return_pred-s.actual_returners
            rows.append(dict(context=context,model=model,period=period,n=len(s),mae=e.abs().mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean(),within30=int((e.abs()<=30).sum()),return_mae=re.abs().mean()))
    return pd.DataFrame(rows)

def paired_intervals(d):
    # Cluster bootstrap entire calendar months to retain both drives in a month.
    # Descriptive uncertainty only: these are reused development periods.
    rng=np.random.default_rng(20261225); rows=[]
    for context,g in d.groupby('context',sort=False):
        w=g.pivot(index='date',columns='model',values='abs_error')
        for period,t in [('pooled',w),('2026',w[w.index.str.startswith('2026')])]:
            months=pd.Index(t.index.str[:7]); unique=months.unique(); groups=[np.where(months==m)[0] for m in unique]
            sample=rng.integers(0,len(groups),size=(10000,len(groups)))
            for model in MODEL_NAMES[1:]:
                diff=(t[model]-t['reference']).to_numpy(); sums=np.array([diff[ix].sum() for ix in groups]); counts=np.array([len(ix) for ix in groups]); boot=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)
                rows.append(dict(context=context,model=model,period=period,n=len(diff),delta_mae=diff.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    return pd.DataFrame(rows)

def main():
    v0=load_visits_chunked(P/'Guest-Visit-Export(data) (11).csv')
    v1=load_visits_chunked('../upload/Guest-Visit-Export(data) (12).csv')
    v=pd.concat([v0,v1[v1.date==date(2026,12,19)]],ignore_index=True).sort_values(['guest_id','date']).reset_index(drop=True)
    cal=confirmed_calendar(v,load_config('config/drive_calendar.yaml'),load_overrides(P/'christmas_calendar_overrides.csv'))
    assert len(cal)==80
    panel=build_training_panel(v,cal).sort_values(['guest_id','date']).reset_index(drop=True)
    g=panel.groupby('guest_id',sort=False)
    previous_misses=g.consecutive_core_misses.shift(1)
    panel['last6_attended']=g.attended_prev_core.rolling(6,min_periods=1).sum().reset_index(level=0,drop=True).sort_index()
    panel['state']=np.select([panel.prior_core_opps<=3,panel.attended_prev_core.eq(1)&previous_misses.ge(6),panel.consecutive_core_misses.ge(12),panel.consecutive_core_misses.ge(6),panel.last6_attended.ge(3)],['recently_observed','reactivated','long_dormant','dormant','consistent'],default='intermittent')
    evs=['toy','backpack','thanksgiving','christmas']
    panel['event']=np.select([panel[e].eq(1) for e in evs],evs,default='ordinary')
    # Individual evidence is restricted to earlier opportunities in the SAME state,
    # drive position and event class; event-specific cells with little evidence shrink.
    comp=panel.groupby(['guest_id','state','drive_position','event'],sort=False,observed=True)
    panel['prior_n']=comp.cumcount()
    panel['prior_k']=comp.target.cumsum()-panel.target
    assert panel.prior_k.between(0,panel.prior_n).all()
    # Verify strictly earlier evidence using first/last occurrence of same key.
    previous_date=comp.date.shift(1)
    observed=previous_date.notna()
    assert previous_date[observed].lt(panel.date[observed]).all()
    # Recency score uses the previous core-drive outcome feature (available ex ante).
    # Start new households with a Beta(0.5,0.5) smoothing prior; only genuine prior
    # opportunities receive weight. No current-drive labels enter this score.
    guest_change=panel.guest_id.ne(panel.guest_id.shift()).to_numpy()
    ops=panel.prior_core_opps.to_numpy(); lag=panel.attended_prev_core.to_numpy()
    assert np.all(ops[guest_change]<=1)
    assert np.all(np.diff(ops)[~guest_change[1:]]==1)
    decay=2**(-1/ENGAGEMENT_HALF_LIFE); engagement=np.empty(len(panel)); a=b=0.
    for j,(new,n,y) in enumerate(zip(guest_change,ops,lag)):
        if new:a=b=0.
        valid=float(n>0)
        a=decay*a+valid*y; b=decay*b+valid
        engagement[j]=(a+.5)/(b+1.)
    panel['logit_engagement']=np.log(engagement/(1-engagement))
    # One continuous engagement variable plus predetermined calendar controls.
    fields=['logit_engagement','second_drive',*evs,'month_sin','month_cos']
    # Cohort baseline uses exactly the earlier archived state definition.
    cohort=panel.groupby(['date','drive_position','event','state'],sort=True,observed=True).target.agg(attended='sum',eligible='size').reset_index();cohort['rate']=cohort.attended/cohort.eligible
    seed=pd.read_csv(P/'dynamic_household_drive_results.csv').sort_values('date').reset_index(drop=True)
    econ={b:pd.read_csv(P/'economic_sources'/f'backtest_drives_extra{b}.csv').sort_values('date').reset_index(drop=True) for b in (0,30)}
    for b,t in econ.items():
        assert t.date.equals(seed.date) and t.actual_total.equals(seed.actual) and t.position.equals(seed.pos)
    dates=np.array(panel.date); y=panel.target.to_numpy(dtype=int); features=panel[fields].to_numpy(dtype=float)
    n_train_dates=panel.groupby('date').target.transform('size').to_numpy(); weights=DRIVE_WEIGHT/n_train_dates
    refits=[]; print('Private prior-only panel prepared:',len(panel),'rows;',len(cal),'drives',flush=True)
    for i,r in enumerate(seed.itertuples(),1):
        d=date.fromisoformat(r.date); train=dates<d; test=dates==d
        assert int(y[test].sum())==r.actual_returners and train.any()
        history=cohort[cohort.date<d]; current=panel.loc[test,['state','drive_position','event','prior_n','prior_k']]
        rate={s:rate_for(history,s,int(r.pos),r.event) for s in current.state.unique()}
        q=current.state.map(rate).to_numpy(dtype=float)
        assert abs(q.sum()-r.state_dynamic_return)<1e-8
        posterior=(current.prior_k.to_numpy()+BAYES_PRIOR_OPPS*q)/(current.prior_n.to_numpy()+BAYES_PRIOR_OPPS)
        assert np.all((posterior>=0)&(posterior<=1))
        scaler=StandardScaler().fit(features[train],sample_weight=weights[train])
        model=LogisticRegression(C=LOGIT_C,max_iter=300,solver='lbfgs',tol=1e-7)
        model.fit(scaler.transform(features[train]),y[train],sample_weight=weights[train])
        assert model.n_iter_[0]<model.max_iter
        exponential=model.predict_proba(scaler.transform(features[test]))[:,1]
        refits.append(dict(date=r.date,reference_return=q.sum(),bayesian_return=posterior.sum(),exponential_engagement_return=exponential.sum(),combined_return=MIX*posterior.sum()+(1-MIX)*exponential.sum()))
        if i%8==0 or i==46:print('Completed chronological forecasts:',i,'/46',flush=True)
    returns=pd.DataFrame(refits)
    records=[]
    for context,raw_base,expected_base in [('no_economics',seed.state_dynamic_raw,seed.state_dynamic_pred),('unemployment_release',econ[0].dynamic_unemployment_raw,econ[0].dynamic_unemployment),('unemployment_plus30',econ[30].dynamic_unemployment_raw,econ[30].dynamic_unemployment)]:
        prior={m:[] for m in MODEL_NAMES}
        for i,r in enumerate(seed.itertuples()):
            x=returns.iloc[i]; assert x.date==r.date
            for m in MODEL_NAMES:
                ret=x.reference_return if m in ['reference','adaptive_bias'] else x[m+'_return']
                # Identical first-observed and direct Ridge branches, change only return count.
                raw=float(raw_base.iloc[i])+.5*(ret-x.reference_return)
                pred=(adaptive_bias if m in ['adaptive_bias','combined'] else fixed_bias)(raw,prior[m],r.pos)
                if m=='reference':assert abs(pred-expected_base.iloc[i])<1e-8
                rec=dict(context=context,model=m,date=r.date,pos=r.pos,event=r.event,actual=r.actual,actual_returners=r.actual_returners,return_pred=ret,raw=raw,pred=pred,abs_error=abs(pred-r.actual))
                prior[m].append(rec); records.append(rec)
    results=pd.DataFrame(records); assert len(results)==3*5*46
    results.to_csv(OUT/'private_drive_predictions.csv',index=False)
    metrics=summarize(results);metrics.to_csv(OUT/'aggregate_metrics.csv',index=False)
    intervals=paired_intervals(results);intervals.to_csv(OUT/'paired_mae_intervals.csv',index=False)
    for context in metrics.context.unique():
        print('\n'+context,flush=True)
        print(metrics[metrics.context.eq(context)].pivot(index='model',columns='period',values='mae').round(3).to_string(),flush=True)
    print('\nPaired descriptive intervals, negative favors challenger:',flush=True);print(intervals.round(3).to_string(index=False),flush=True)
    print('PASS: aligned all 46 targets; reproduced all three reference forecasts; prior-only cohort/individual features; strictly earlier logistic training and residual calibration.',flush=True)
if __name__=='__main__':main()
