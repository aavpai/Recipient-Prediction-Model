"""Small deterministic checks, executable with unittest or pytest."""
import unittest
from datetime import date
from types import SimpleNamespace
import pandas as pd
from seva_model.candidate_v2 import released_unemployment, first_observed_growth, rate_for

class CandidateV2Tests(unittest.TestCase):
    def test_release_buffer_strict(self):
        d=pd.DataFrame({'month':pd.to_datetime(['2026-09-01','2026-10-01']), 'unemployment_release':pd.to_datetime(['2026-10-01','2026-11-01']), 'unemployment':[.04,.05]})
        self.assertEqual(released_unemployment(d,date(2026,12,1))[0], .04)
        self.assertEqual(released_unemployment(d,date(2026,12,2))[0], .05)
    def test_first_observed_growth_bound(self):
        h=pd.DataFrame([{'date':date(2025,1,11),'position':1,'new_recipients':50,'first_seen90':100}, {'date':date(2026,1,1),'position':2,'new_recipients':90,'first_seen90':100}])
        r=SimpleNamespace(date=date(2026,1,10),position=1,first_seen90=400)
        adjusted,base,factor=first_observed_growth(h,r)
        self.assertEqual(base,50);self.assertAlmostEqual(factor,1.5**.5);self.assertAlmostEqual(adjusted,50*1.5**.5)
    def test_sparse_state_fallback(self):
        h=pd.DataFrame([{'state':'consistent','drive_position':1,'event':'ordinary','date':date(2025,1,1),'attended':20,'eligible':50,'rate':.4}])
        self.assertAlmostEqual(rate_for(h,'unseen',1,'ordinary'),.4)
        self.assertAlmostEqual(rate_for(h,'consistent',1,'ordinary'),.4)
if __name__=='__main__':unittest.main()


def test_streaming_cohorts_equal_original():
    from test_planning import synthetic_data
    from seva_model.candidate_v2 import stream_cohort,cohort_table,with_states,stream_returning_count,returning_count
    from seva_model.features import build_training_panel,build_future_scoring_frame
    from seva_model.calendar import future_drive_meta
    visits,calendar,cfg,_,_=synthetic_data()
    meta=future_drive_meta(date(2025,2,7),1,cfg)
    old=with_states(pd.concat([build_training_panel(visits,calendar),build_future_scoring_frame(visits,calendar,meta)],ignore_index=True))
    old_cohort=cohort_table(old)
    new_cohort,target=stream_cohort(visits,calendar,meta)
    keys=['date','drive_position','event','state']
    pd.testing.assert_frame_equal(old_cohort.sort_values(keys).reset_index(drop=True),new_cohort.sort_values(keys).reset_index(drop=True),check_dtype=False)
    assert abs(stream_returning_count(new_cohort,target)-returning_count(old_cohort,old[old.date.eq(meta['date'])]))<1e-9


def test_candidate_dashboard_auth_setup_and_csrf(monkeypatch):
    import re
    import webapp
    from seva_model import candidate_storage
    monkeypatch.setattr(webapp,'AUTH_READY',True)
    monkeypatch.setattr(webapp.app,'secret_key','synthetic-test-secret')
    monkeypatch.setitem(webapp.app.config,'SESSION_COOKIE_SECURE',False)
    monkeypatch.delenv('SEVA_CANDIDATE_V2_ENABLED',raising=False)
    monkeypatch.delenv('SEVA_CANDIDATE_V2_PREVIEW',raising=False)
    c=webapp.app.test_client();assert c.get('/candidate-v2').status_code==302
    with c.session_transaction() as s:s['authenticated']=True
    assert c.get('/candidate-v2').status_code==404
    monkeypatch.setenv('SEVA_CANDIDATE_V2_ENABLED','true')
    monkeypatch.setattr(webapp.storage,'is_configured',lambda:True)
    monkeypatch.setattr(webapp.storage,'get_status',lambda:{'initialized':True,'latest_core_drive':date(2026,12,19)})
    monkeypatch.setattr(candidate_storage,'load_seed',lambda:None)
    monkeypatch.setattr(candidate_storage,'fetch_forecasts',lambda:[])
    html=c.get('/candidate-v2').get_data(as_text=True)
    assert 'Validate &amp; install calibration' in html
    assert c.post('/candidate-v2',data={'action':'setup'}).status_code==400
    token=re.search(r'name="csrf_token" value="([^"]+)"',html).group(1)
    response=c.post('/candidate-v2',data={'csrf_token':token,'action':'preview'})
    assert response.status_code==400 and 'Install the private calibration CSV first' in response.get_data(as_text=True)
    monkeypatch.setattr(candidate_storage,'load_seed',lambda:pd.DataFrame({'fixture':[1]}))
    html=c.get('/candidate-v2').get_data(as_text=True)
    assert 'Preview estimate' in html
    monkeypatch.delenv('SEVA_CANDIDATE_V2_RECORD',raising=False)
    assert 'Calculate &amp; record' not in c.get('/candidate-v2').get_data(as_text=True)
    monkeypatch.setenv('SEVA_CANDIDATE_V2_RECORD','true')
    assert 'Calculate &amp; record' in c.get('/candidate-v2').get_data(as_text=True)


def test_candidate_ledger_and_install(tmp_path,monkeypatch):
    import os,uuid,hashlib
    from datetime import timedelta
    import pytest
    if not os.environ.get('DATABASE_URL'):pytest.skip('Requires disposable PostgreSQL')
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
    from seva_model import storage,candidate_storage as cs,planning
    from seva_model.calendar import future_drive_meta
    from seva_model.total_accuracy import build_total_features
    from test_planning import synthetic_data
    url=os.environ['DATABASE_URL'].replace('postgres://','postgresql://',1);schema='candidate_test_'+uuid.uuid4().hex
    with psycopg.connect(url) as root:root.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    try:
        monkeypatch.setattr(storage,'_connect',lambda:psycopg.connect(url,row_factory=dict_row,options=f'-c search_path={schema}'))
        v,_,cfg,_,_=synthetic_data();start=planning.planning_today()-timedelta(days=1000)
        # Closed synthetic schedule of 46 opportunities, two dates per month.
        dates=[date(2023+i//24,1+(i//2)%12,7 if i%2==0 else 21) for i in range(46)]
        fixture=v.iloc[:10].copy();frames=[]
        for i,d in enumerate(dates):
            z=fixture.copy();z['date']=d;z['visit_id']=[f'{i}-{j}' for j in range(len(z))];frames.append(z)
        visits=pd.concat(frames,ignore_index=True);overrides=pd.DataFrame({'date':dates,'position':[1+i%2 for i in range(46)]});cal=planning.confirmed_calendar(visits,cfg,overrides)
        storage.initialize_history(visits,cal,'candidate-fixture')
        agg=build_total_features(visits,cal);t=pd.DataFrame({'date':agg.date.astype(str),'context':'unemployment_plus30','model':'growth_seasonal','pos':agg.position,'actual':agg.actual_total,'raw':agg.actual_total.astype(float),'total_pred':agg.actual_total.astype(float)})
        raw=t[cs.SEED_FIELDS].to_csv(index=False,lineterminator='\n').encode();monkeypatch.setattr(cs,'SEED_SHA256',hashlib.sha256(raw).hexdigest())
        assert cs.load_seed() is None
        with pytest.raises(ValueError,match='original'):cs.install_seed(raw+b'X',cfg,overrides)
        cs.install_seed(raw,cfg,overrides);assert len(cs.load_seed())==46
        cs.install_seed(raw,cfg,overrides) # same trusted seed, idempotent
        today=planning.planning_today();future=today+timedelta(days=2)
        payload={'drive_date':str(future),'position':1,'version':cs.VERSION,'issued_on':str(today),'snapshot':planning.snapshot_fingerprint(visits,cal),'expected_total':50.,'base_total':50.,'planning_capacity':80}
        assert cs.record_forecast(payload,cfg,overrides)['expected_total']==50
        assert cs.record_forecast({**payload,'expected_total':30.,'planning_capacity':70},cfg,overrides)['expected_total']==50
        with pytest.raises(ValueError,match='different position'):cs.record_forecast({**payload,'position':2},cfg,overrides)
        with pytest.raises(ValueError,match='no longer future'):cs.record_forecast({**payload,'drive_date':str(today)},cfg,overrides)
        assert cs.fetch_forecasts()[0]['actual_total'] is None
        past=today-timedelta(days=1)
        with storage._connect() as conn:
            conn.execute('INSERT INTO candidate_forecasts(model_version,drive_date,position,issued_at,snapshot_sha256,payload) VALUES (%s,%s,1,%s::date - interval \'1 day\',%s,%s)',(cs.VERSION,past,past,payload['snapshot'],Jsonb({**payload,'drive_date':str(past)})))
        completed=visits.iloc[:3].copy();completed['date']=past;storage.apply_drive(completed,future_drive_meta(past,1,cfg),'completed')
        records=cs.fetch_forecasts();assert records[0]['actual_total']==3 and cs.metrics(records)['n']==1 and cs.metrics(records)['mae']==47
    finally:
        with psycopg.connect(url) as root:root.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
