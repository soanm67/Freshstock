"""Inference only. Never trains or modifies the exported models."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'models/model_config.json').read_text())


def load_data():
    h = pd.read_csv(ROOT / 'data/historical_sales.csv', parse_dates=['dt'])
    h = h.sort_values(['store_id', 'product_id', 'dt']).reset_index(drop=True)
    p = pd.read_csv(ROOT / 'data/product_segmentation.csv')
    return h, p


def load_models(strict=True):
    if strict and sklearn.__version__ != CONFIG['sklearn_version']:
        raise RuntimeError(f"Expected scikit-learn {CONFIG['sklearn_version']}; found {sklearn.__version__}. Install requirements.txt in a clean Python environment.")
    return tuple(joblib.load(ROOT / 'models' / f) for f in [
        'sales_prediction_model.joblib', 'stockout_prediction_model.joblib',
        'product_segmentation_model.joblib', 'cluster_scaler.joblib'])


def build_features(history, date, holiday):
    """Only use the seven consecutive days strictly before the prediction date."""
    date = pd.Timestamp(date).normalize()
    h = history.loc[history.dt < date].sort_values('dt').tail(7)
    expected = pd.date_range(date - pd.Timedelta(days=7), periods=7)
    if len(h) != 7 or not np.array_equal(h.dt.to_numpy(), expected.to_numpy()):
        raise ValueError('Seven consecutive preceding days of history are required.')
    s = h.sale_amount.astype(float).to_numpy()
    o = h.stock_hour6_22_cnt.astype(float).to_numpy()
    f = dict(day_of_week=date.dayofweek, month=date.month, day_of_month=date.day,
             is_weekend=int(date.dayofweek >= 5), holiday_flag=int(holiday),
             sales_lag_1=s[-1], sales_lag_3=s[-3], sales_lag_7=s[-7],
             sales_mean_3=s[-3:].mean(), sales_mean_7=s.mean(), sales_std_7=s.std(ddof=1),
             stockout_lag_1=o[-1], stockout_mean_7=o.mean(), discount_lag_1=float(h.discount.iloc[-1]),
             stockout_lag_2=o[-2], stockout_lag_3=o[-3], stockout_lag_7=o[-7],
             stockout_freq_3=(o[-3:]>0).mean(), stockout_freq_7=(o>0).mean(),
             stockout_std_7=o.std(ddof=1), zero_sales_freq_7=(s==0).mean())
    return pd.DataFrame([f])


def forecast(history, date, holiday, models):
    reg, clf, _, _ = models
    f = build_features(history, date, holiday)
    xr = f[CONFIG['regression_features']]
    xc = f[CONFIG['classification_features']]
    pred = float(reg.predict(xr)[0])
    score = float(clf.predict_proba(xc)[0, list(clf.classes_).index(1)])
    return pred, score, f


def segment(profile, models):
    _, _, kmeans, scaler = models
    return int(kmeans.predict(scaler.transform(profile[CONFIG['clustering_features']]))[0])


def result(name):
    return pd.read_csv(ROOT / 'results' / (name + '.csv'))
