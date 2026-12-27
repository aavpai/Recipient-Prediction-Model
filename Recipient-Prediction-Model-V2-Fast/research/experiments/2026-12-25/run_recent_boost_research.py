from datetime import date
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from seva_model.features import FEATURES, build_training_panel
from seva_model.calendar import infer_core_calendar, load_overrides
from seva_model.config import load_config
from seva_model.io import load_visits_chunked
from seva_model.backtest import run_walk_forward_backtest

visits = load_visits_chunked('../private_data/Guest-Visit-Export(data) (11).csv')
calendar = infer_core_calendar(visits, load_config('config/drive_calendar.yaml'), load_overrides('config/drive_calendar_overrides.csv'))
panel = build_training_panel(visits, calendar)
print('Training panel dimensions',panel.shape,flush=True)

def recent_boost(train):
    age = (pd.Timestamp(max(train.date)) - pd.to_datetime(train.date)).dt.days.to_numpy()
    weights = np.exp2(-age / 365.0)
    weights /= weights.mean()
    model = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250,max_leaf_nodes=31,min_samples_leaf=80,l2_regularization=1.0,random_state=42)
    model.fit(train[FEATURES].to_numpy(dtype=float),train.target.to_numpy(dtype=int),sample_weight=weights)
    print('Fit through',max(train.date),flush=True)
    return model
drives, summary, _ = run_walk_forward_backtest(panel,date(2025,1,1),model_trainer=recent_boost)
drives.to_csv('../private_data/recent_boost_drives.csv',index=False)
print('Result',summary['model'],flush=True)
