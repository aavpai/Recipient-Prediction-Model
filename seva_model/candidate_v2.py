"""Research candidate 29.724 development MAE. Private, read-only forecasting.
All historical features are prior-only; economic observations must be available
before the issue date (including the fixed 30-day buffer). No production writes.
"""
from __future__ import annotations
from datetime import date
import numpy as np
import pandas as pd
from .features import build_training_panel, build_future_scoring_frame
from .total_accuracy import build_total_features, ACTIVE_FEATURES, _ridge_forecast
from .planning import apply_planning_calibration, snapshot_fingerprint

VERSION='dynamic-growth-unemployment-v2-candidate'
BUFFER=30
EVENTS=['toy','backpack','thanksgiving','christmas']

def with_states(panel):
    p=panel.sort_values(['guest_id','date']).reset_index(drop=True).copy()
    g=p.groupby('guest_id',sort=False)
    previous_misses=g.consecutive_core_misses.shift(1)
    last6=g.attended_prev_core.rolling(6,min_periods=1).sum().reset_index(level=0,drop=True).sort_index()
    p['state']=np.select([p.prior_core_opps<=3,p.attended_prev_core.eq(1)&previous_misses.ge(6),p.consecutive_core_misses.ge(12),p.consecutive_core_misses.ge(6),last6.ge(3)],['recently_observed','reactivated','long_dormant','dormant','consistent'],default='intermittent')
    p['event']=np.select([p[e].eq(1) for e in EVENTS],EVENTS,default='ordinary')
    return p

def cohort_table(p):
    h=p[p.target.notna()].groupby(['date','drive_position','event','state'],sort=True,observed=True).target.agg(attended='sum',eligible='size').reset_index()
    h['rate']=h.attended/h.eligible
    return h

def _shrink(t,parent,n=3.):return (t.rate.sum()+n*parent)/(len(t)+n)

def rate_for(h,state,pos,event):
    st=h[h.state==state]
    if st.empty:return float(h.attended.sum()/h.eligible.sum()) if len(h) else .1
    broad=st.rate.mean(); ph=st[st.drive_position==pos]
    same=ph[ph.event.eq('ordinary') if event=='ordinary' else ph.event.ne('ordinary')]
    long=_shrink(same,_shrink(ph,broad))
    return _shrink(same[same.event==event],long) if event!='ordinary' else _shrink(same.sort_values('date').tail(6),long)

def returning_count(h,target):
    dates=target.date.unique();assert len(dates)==1
    history=h[h.date<dates[0]]
    groups=target.groupby(['state','drive_position','event'],observed=True).size()
    return float(sum(n*rate_for(history,state,pos,event) for (state,pos,event),n in groups.items()))

STATE_NAMES = ['recently_observed','reactivated','long_dormant','dormant','consistent','intermittent']


def stream_cohort(visits, calendar, future_meta=None):
    """Build exact historical cohort sufficient statistics in bounded memory.

    Each known guest receives one opportunity per confirmed drive; first-seen
    households at that drive enter the state after scoring. Keep only six lag bits
    and the previous panel-row miss count, matching with_states(). No guest-level
    training panel is materialized.
    """
    first = visits.groupby('guest_id', sort=False).date.min()
    ids = pd.Index(first.index)
    earliest = pd.to_datetime(first).to_numpy(dtype='datetime64[D]')
    n = len(ids)
    opp = np.zeros(n, dtype=np.int32); misses = opp.copy()
    previous_misses = np.full(n, -1, dtype=np.int32)
    prev_att = np.zeros(n, dtype=np.int8); bits = np.zeros(n, dtype=np.uint8)
    bit_count = np.array([int(k).bit_count() for k in range(64)])
    attendees = {d: ids.get_indexer(g.guest_id) for d,g in visits.groupby('date',sort=False)}
    history=[]; target=None
    for meta in [*calendar.sort_values('date').to_dict('records'), *([future_meta] if future_meta else [])]:
        d = meta['date']; known = earliest < np.datetime64(d, 'D'); new = earliest == np.datetime64(d,'D')
        ix = np.flatnonzero(known); pos=int(meta['position']); event=next((e for e in EVENTS if meta.get(e,0)), 'ordinary')
        bits[ix]=((bits[ix]<<1)|prev_att[ix])&63
        state = np.select([opp[ix]<=3,(prev_att[ix]==1)&(previous_misses[ix]>=6),misses[ix]>=12,misses[ix]>=6,bit_count[bits[ix]]>=3], [0,1,2,3,4],default=5)
        eligible=np.bincount(state,minlength=6)
        if future_meta is not None and d==future_meta['date']:
            target=(pos,event,eligible);break
        attended=np.zeros(n,dtype=bool); attended[attendees.get(d,[])]=True
        hit=np.bincount(state,weights=attended[ix].astype(int),minlength=6)
        for k in range(6):
            if eligible[k]:history.append(dict(date=d,drive_position=pos,event=event,state=STATE_NAMES[k],attended=int(hit[k]),eligible=int(eligible[k]),rate=hit[k]/eligible[k]))
        previous_misses[ix]=misses[ix];opp[ix]+=1;misses[ix]=np.where(attended[ix],0,misses[ix]+1);prev_att[ix]=attended[ix]
        opp[new]=1;misses[new]=0;prev_att[new]=1
    return pd.DataFrame(history),target


def stream_returning_count(cohort,target):
    pos,event,eligible=target
    return float(sum(int(n)*rate_for(cohort,state,pos,event) for state,n in zip(STATE_NAMES,eligible) if n))


def first_observed_growth(history,row):
    same=history[history.position.eq(row.position)]
    matched=same[same.date.map(lambda d:d.year==row.date.year-1 and d.month==row.date.month)]
    if len(matched)>1:raise ValueError('Ambiguous prior-year comparable drive.')
    seasonal=float(matched.new_recipients.iloc[0]) if len(matched) else float(same.new_recipients.tail(6).mean() if len(same) else history.new_recipients.mean())
    growth=1.
    if len(matched) and matched.first_seen90.iloc[0]>0 and row.first_seen90>0:
        growth=float(np.clip(row.first_seen90/matched.first_seen90.iloc[0],.5,1.5))**.5
    return seasonal*growth,seasonal,growth

def read_economics(path):
    t=pd.read_csv(path,usecols=['month','unemployment','unemployment_release'],parse_dates=['month','unemployment_release']).sort_values('month')
    if t.month.isna().any() or t.month.duplicated().any() or t.unemployment.dropna().between(0,1).eq(False).any():raise ValueError('Invalid public unemployment series.')
    avail=t.unemployment.notna()&t.unemployment_release.notna()
    if not (t.loc[avail,'unemployment_release']>t.loc[avail,'month']).all():raise ValueError('Invalid public series release dates.')
    return t

def released_unemployment(econ,cutoff):
    eligible=econ[econ.unemployment.notna()&((econ.unemployment_release+pd.Timedelta(days=BUFFER))<pd.Timestamp(cutoff))]
    if eligible.empty:return np.nan,None,None
    r=eligible.iloc[-1];return float(r.unemployment),r.month.date().isoformat(),r.unemployment_release.date().isoformat()

def direct_count(history,row,econ,issue_date):
    train=history.iloc[6:].copy();test=pd.DataFrame([row.to_dict()]);
    if len(train)<12:raise ValueError('Need at least 18 confirmed historical drives.')
    train['unemployment']=[released_unemployment(econ,d)[0] for d in train.date]
    u,month,release=released_unemployment(econ,issue_date)
    if not np.isfinite(u):raise ValueError('No unemployment observation available under the fixed release buffer.')
    test['unemployment']=u
    if train.unemployment.notna().sum()<12:raise ValueError('Insufficient released historical unemployment values.')
    return _ridge_forecast(train,test,ACTIVE_FEATURES+['unemployment'],10),u,month,release

def validated_seed(path,aggregate):
    # Trusted locally configured archive; never accept a user upload. Reconcile
    # actuals, model identity, exact position and historical calibration formula.
    t=path.copy() if isinstance(path,pd.DataFrame) else pd.read_csv(path);required={'date','context','model','pos','actual','raw','total_pred'}
    if not required.issubset(t):raise ValueError('Invalid candidate calibration file.')
    t=t[t.context.eq('unemployment_plus30')&t.model.eq('growth_seasonal')].copy();t['date']=pd.to_datetime(t.date,errors='raise').dt.date;t=t.sort_values('date')
    if len(t)<12 or t.date.duplicated().any() or not set(t.date).issubset(aggregate.date):raise ValueError('Calibration dates do not match private history.')
    h=aggregate.set_index('date');rows=[]
    for r in t.itertuples():
        target=h.loc[r.date]
        if r.actual!=target.actual_total or r.pos!=target.position or not np.isfinite([r.raw,r.total_pred]).all() or min(r.raw,r.total_pred)<0:raise ValueError('Candidate calibration does not reconcile to observed history.')
        same=[v for v in rows if v['position']==r.pos][-6:];ref=max(0.,r.raw-sum(v['base_total']-v['actual_total'] for v in same)/(len(same)+3))
        if not np.isclose(ref,r.total_pred,atol=1e-8,rtol=0):raise ValueError('Prior-only calibration mismatch.')
        rows.append(dict(date=str(r.date),position=int(r.pos),base_total=float(r.raw),expected_total=float(r.total_pred),actual_total=int(r.actual),source='historical development'))
    return rows

def forecast_candidate(visits,calendar,meta,econ,calibration_path,issue_date,minimum_reserve=30,prospective=()):
    future=meta['date']
    if future<=issue_date or future<=max(visits.date) or issue_date<max(visits.date):raise ValueError('Choose a future distribution date after the imported history and issue date.')
    if future>issue_date+pd.Timedelta(days=45):raise ValueError('Preview drives within the next 45 days.')
    if int(meta['position']) not in (1,2):raise ValueError('Invalid drive position.')
    agg=build_total_features(visits,calendar,future_meta=meta);history=agg.iloc[:-1];row=agg.iloc[-1]
    seed=validated_seed(calibration_path,history)
    cohort,target=stream_cohort(visits,calendar,meta)
    if target is None or not target[2].sum():raise ValueError('No previously observed households.')
    ret=stream_returning_count(cohort,target)
    new,seasonal,growth=first_observed_growth(history,row)
    direct,u,month,release=direct_count(history,row,econ,issue_date)
    base=.5*(ret+new)+.5*direct
    if not np.isfinite([ret,new,direct,base]).all() or min(ret,new,direct,base)<0:raise ValueError('Invalid candidate count.')
    from .planning import calibration_rows
    c=apply_planning_calibration(base,int(meta['position']),calibration_rows(seed,list(prospective),future),minimum_reserve)
    return dict(version=VERSION,drive_date=str(future),position=int(meta['position']),issued_on=str(issue_date),trained_through=str(max(visits.date)),snapshot=snapshot_fingerprint(visits,calendar),returning=ret,first_observed=new,seasonal_new=seasonal,growth_factor=growth,direct_total=direct,base_total=base,unemployment=u,unemployment_month=month,unemployment_release=release,**c)
