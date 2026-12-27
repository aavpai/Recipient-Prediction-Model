"""Private, versioned candidate ledger and one-time calibration installation.
Never stores guest identifiers in candidate tables or overwrites a forecast.
"""
from __future__ import annotations
from datetime import date
from io import BytesIO
import hashlib
import math
import pandas as pd
from psycopg.types.json import Jsonb
from . import storage,planning_storage
from .candidate_v2 import VERSION,validated_seed
from .planning import snapshot_fingerprint
from .total_accuracy import build_total_features

SEED_SHA256='352d77b4178a9f074de8329ef7387e3d0bc1561213e0f97f2ec975f11bd2127f'
SEED_FIELDS=['date','context','model','pos','actual','raw','total_pred']
SCHEMA=("""CREATE TABLE IF NOT EXISTS candidate_setup (
 model_version TEXT PRIMARY KEY, installed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 seed_sha256 TEXT NOT NULL, seed_rows JSONB NOT NULL)""",
 """CREATE TABLE IF NOT EXISTS candidate_forecasts (
 model_version TEXT NOT NULL, drive_date DATE NOT NULL,
 position SMALLINT NOT NULL CHECK(position IN (1,2)),
 issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), snapshot_sha256 TEXT NOT NULL,
 payload JSONB NOT NULL, PRIMARY KEY(model_version,drive_date))""")

def ensure_schema():
    storage.ensure_schema()
    with storage._connect() as conn:
        for stmt in SCHEMA:conn.execute(stmt)

def parse_seed(raw):
    if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=SEED_SHA256:
        raise ValueError('Use the original, unedited candidate v2 calibration CSV.')
    frame=pd.read_csv(BytesIO(raw))
    if frame.columns.tolist()!=SEED_FIELDS or len(frame)!=46:raise ValueError('Incorrect calibration schema.')
    if not frame.context.eq('unemployment_plus30').all() or not frame.model.eq('growth_seasonal').all():raise ValueError('Incorrect model.')
    return frame

def load_seed():
    ensure_schema()
    with storage._connect() as conn:
        row=conn.execute('SELECT seed_sha256,seed_rows FROM candidate_setup WHERE model_version=%s',(VERSION,)).fetchone()
    if row is None:return None
    if row['seed_sha256']!=SEED_SHA256:raise ValueError('Stored calibration version mismatch.')
    return pd.DataFrame(row['seed_rows'],columns=SEED_FIELDS)

def install_seed(raw,config,overrides):
    frame=parse_seed(raw);ensure_schema()
    # Lock normalized history during validation and one-time insertion. No raw
    # visits or identifiers enter the calibration table.
    with storage._connect() as conn:
        conn.execute('LOCK TABLE recipient_visits,core_drives IN SHARE MODE')
        visits,calendar=planning_storage._snapshot(conn,config,overrides)
        validated_seed(frame,build_total_features(visits,calendar))
        conn.execute('INSERT INTO candidate_setup(model_version,seed_sha256,seed_rows) VALUES (%s,%s,%s) ON CONFLICT (model_version) DO NOTHING',(VERSION,SEED_SHA256,Jsonb(frame.to_dict('records'))))
        existing=conn.execute('SELECT seed_sha256 FROM candidate_setup WHERE model_version=%s',(VERSION,)).fetchone()
        if existing['seed_sha256']!=SEED_SHA256:raise ValueError('A different calibration is already installed.')

def fetch_forecasts():
    ensure_schema()
    with storage._connect() as conn:
        rows=conn.execute("""SELECT f.drive_date,f.position,f.issued_at,f.model_version,f.payload,
        CASE WHEN d.position=f.position AND d.drive_date <= (NOW() AT TIME ZONE 'America/Los_Angeles')::date
        AND (f.issued_at AT TIME ZONE 'America/Los_Angeles')::date < f.drive_date
        THEN (SELECT COUNT(*) FROM recipient_visits v WHERE v.visit_date=f.drive_date) ELSE NULL END AS actual_total,
        CASE WHEN d.position IS NOT NULL AND d.position<>f.position THEN true ELSE false END AS position_mismatch
        FROM candidate_forecasts f LEFT JOIN core_drives d ON d.drive_date=f.drive_date
        WHERE f.model_version=%s ORDER BY f.drive_date""",(VERSION,)).fetchall()
    return [dict(r) for r in rows]

def prospective_rows(records,calendar):
    positions=calendar.set_index('date').position.to_dict()
    return [dict(date=str(r['drive_date']),position=r['position'],base_total=float(r['payload']['base_total']),expected_total=float(r['payload']['expected_total']),actual_total=int(r['actual_total']),source='prospective') for r in records if r['actual_total'] is not None and not r['position_mismatch'] and positions.get(r['drive_date'])==r['position']]

def record_forecast(payload,config,overrides):
    ensure_schema();target=date.fromisoformat(payload['drive_date']);position=int(payload['position'])
    if payload['version']!=VERSION or position not in (1,2):raise ValueError('Invalid forecast version or position.')
    counts=[payload[k] for k in ('base_total','expected_total','planning_capacity')]
    if not all(math.isfinite(x) and x>=0 for x in counts) or payload['planning_capacity']<payload['expected_total']+30:raise ValueError('Invalid forecast totals.')
    with storage._connect() as conn:
        conn.execute('LOCK TABLE recipient_visits,core_drives IN SHARE MODE')
        current=conn.execute("SELECT (NOW() AT TIME ZONE 'America/Los_Angeles')::date AS today").fetchone()['today']
        if target<=current or payload['issued_on']!=str(current):raise ValueError('Issue date changed or target no longer future.')
        existing=conn.execute('SELECT position,payload FROM candidate_forecasts WHERE model_version=%s AND drive_date=%s',(VERSION,target)).fetchone()
        if existing:
            if existing['position']!=position:raise ValueError('A different position is recorded for that date.')
            return existing['payload']
        visits,calendar=planning_storage._snapshot(conn,config,overrides)
        if target<=max(visits.date) or snapshot_fingerprint(visits,calendar)!=payload['snapshot']:raise ValueError('History changed; recalculate on current snapshot.')
        setup=conn.execute('SELECT seed_sha256 FROM candidate_setup WHERE model_version=%s',(VERSION,)).fetchone()
        if not setup or setup['seed_sha256']!=SEED_SHA256:raise ValueError('Candidate calibration missing or incompatible.')
        row=conn.execute('INSERT INTO candidate_forecasts(model_version,drive_date,position,snapshot_sha256,payload) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (model_version,drive_date) DO NOTHING RETURNING payload',(VERSION,target,position,payload['snapshot'],Jsonb(payload))).fetchone()
        if row:return row['payload']
        existing=conn.execute('SELECT position,payload FROM candidate_forecasts WHERE model_version=%s AND drive_date=%s',(VERSION,target)).fetchone()
        if existing['position']!=position:raise ValueError('A different position is recorded for that date.')
        return existing['payload']

def metrics(records):
    done=[r for r in records if r['actual_total'] is not None and not r['position_mismatch']]
    if not done:return None
    errors=[r['payload']['expected_total']-r['actual_total'] for r in done]
    return dict(n=len(done),mae=sum(abs(e) for e in errors)/len(done),bias=sum(errors)/len(done),underpredictions=sum(e<0 for e in errors),capacity_shortfalls=sum(r['actual_total']>r['payload']['planning_capacity'] for r in done))
