"""Run after installing requirements: python smoke_test.py"""
import numpy as np
import pandas as pd
from engine import CONFIG, load_data, load_models, forecast, build_features, result

h,p=load_data(); models=load_models()
assert h.shape==(36000,17)
assert len(p)==400
assert list(models[0].feature_names_in_)==CONFIG['regression_features']
assert list(models[1].feature_names_in_)==CONFIG['classification_features']
for (store,product),g in list(h.groupby(['store_id','product_id']))[:10]:
    pred,score,f=forecast(g,g.dt.max()+pd.Timedelta(days=1),0,models)
    assert np.isfinite(pred) and pred>=0 and 0<=score<=1
    assert not f.isna().any().any()
    past=g.tail(7)
    assert np.isclose(f.sales_mean_7.iloc[0],past.sale_amount.mean())
    assert np.isclose(f.stockout_std_7.iloc[0],past.stock_hour6_22_cnt.std())
    # Adding or changing target-day values must not change inference features.
    day=g.dt.iloc[-1]
    before=build_features(g,day,0)
    changed=g.copy();changed.loc[changed.dt==day,'sale_amount']=999999
    changed.loc[changed.dt==day,'stock_hour6_22_cnt']=999
    pd.testing.assert_frame_equal(before,build_features(changed,day,0))
labels=models[2].predict(models[3].transform(p[CONFIG['clustering_features']]))
assert np.array_equal(labels,p.cluster.to_numpy())
assert np.isclose(np.average(result('regression_fairness').MAE,weights=result('regression_fairness').Records),.379968,atol=1e-6)
print('PASS: model loading, prediction inputs, temporal leakage guard, cluster assignments and evaluation consistency.')
