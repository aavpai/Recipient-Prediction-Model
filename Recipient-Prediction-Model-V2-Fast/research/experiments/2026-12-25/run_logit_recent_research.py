from datetime import date
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from seva_model.features import FEATURES, build_training_panel
from seva_model.calendar import infer_core_calendar, load_overrides
from seva_model.config import load_config
from seva_model.io import load_visits_chunked
from seva_model.backtest import run_walk_forward_backtest
from seva_model.operations import load_operational_events

visits = load_visits_chunked('../private_data/Guest-Visit-Export(data) (11).csv')
config = load_config('config/drive_calendar.yaml')
calendar = infer_core_calendar(visits, config, load_overrides('config/drive_calendar_overrides.csv'))
panel = build_training_panel(visits, calendar)
print('Training panel dimensions', panel.shape, flush=True)

def logistic_trainer(train):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, tol=1e-4, solver='lbfgs'))
    age = (pd.Timestamp(max(train.date)) - pd.to_datetime(train.date)).dt.days.to_numpy()
    weights = np.exp2(-age / 365.0)
    weights /= weights.mean()
    model.fit(train[FEATURES].to_numpy(dtype=float), train.target.to_numpy(dtype=int), logisticregression__sample_weight=weights)
    print('Fit through', max(train.date), flush=True)
    return model

drives, summary, _ = run_walk_forward_backtest(panel, date(2025,1,1), model_trainer=logistic_trainer,
                                               operational_events=load_operational_events('config/operational_events.csv'))
drives.to_csv('../private_data/logit_recent_drives.csv',index=False)
print('Result', summary['model'], flush=True)
