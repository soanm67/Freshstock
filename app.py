"""FreshStock AI • inference-only web server. No submitted inputs are stored."""
import os
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from engine import CONFIG, load_data, load_models, forecast, segment, result

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='FreshStock AI', docs_url=None, redoc_url=None)
app.mount('/static', StaticFiles(directory=ROOT/'static'), name='static')
H, P = load_data()
E = json.loads((ROOT/'results/evaluation_results.json').read_text())
GROUPS = H.groupby(['store_id','product_id'])

@lru_cache(maxsize=1)
def models():
    return load_models(strict=os.environ.get('FRESHSTOCK_DEV_ALLOW_VERSION_MISMATCH') != '1')

def records(df):
    return json.loads(df.to_json(orient='records', date_format='iso'))

@app.get('/')
def home():
    return FileResponse(ROOT/'static/index.html')

@app.get('/api/dashboard')
def dashboard():
    daily = H.groupby('dt').agg(sales=('sale_amount','mean'), stockout=('stock_hour6_22_cnt',lambda s: (s>0).mean())).reset_index()
    daily.dt=daily.dt.dt.strftime('%Y-%m-%d')
    clusters=P.groupby(['cluster','cluster_name']).size().reset_index(name='count')
    return dict(records=len(H), pairs=len(P), stores=int(H.store_id.nunique()), products=int(H.product_id.nunique()), daily=records(daily), clusters=records(clusters), evaluation=E, start=H.dt.min().date().isoformat(), end=H.dt.max().date().isoformat())

@app.get('/api/catalog')
def catalog():
    return {str(k):[int(i) for i in sorted(g.product_id.unique())] for k,g in H.groupby('store_id')}

@app.get('/api/history/{store}/{product}')
def history(store:int,product:int):
    try: g=GROUPS.get_group((store,product))
    except KeyError: raise HTTPException(404,'Store and product combination not found.')
    h=g[['dt','sale_amount','stock_hour6_22_cnt','holiday_flag','discount']].copy();h.dt=h.dt.dt.strftime('%Y-%m-%d')
    return records(h)

class ForecastRequest(BaseModel):
    store:int
    product:int
    date:str
    holiday:bool=False

@app.post('/api/predict')
def predict(req:ForecastRequest):
    try:
        g=GROUPS.get_group((req.store,req.product)); d=pd.Timestamp(req.date).normalize()
        if d < g.dt.min()+pd.Timedelta(days=7) or d > g.dt.max()+pd.Timedelta(days=1):
            raise ValueError('Choose a date with seven consecutive previous days of history.')
        pred,score,f=forecast(g,d,req.holiday,models())
        hist=g[g.dt<d].tail(14)[['dt','sale_amount','stock_hour6_22_cnt']].copy();hist.dt=hist.dt.dt.strftime('%Y-%m-%d')
        return dict(prediction=pred, score=score, threshold=CONFIG['stockout_threshold'], alert=score>=CONFIG['stockout_threshold'], baseline=float(f.sales_mean_7.iloc[0]), features={k:float(v) for k,v in f.iloc[0].items()}, history=records(hist), date=d.date().isoformat(), retrospective=bool(d<=g.dt.max()))
    except (ValueError,KeyError,TypeError) as ex: raise HTTPException(400,str(ex))
    except RuntimeError as ex: raise HTTPException(503,str(ex))

@app.get('/api/segments')
def segments():
    summary=P.groupby(['cluster','cluster_name','recommendation']).agg(count=('product_id','size'),avg_sales=('avg_sales','mean'),stockout_frequency=('stockout_frequency','mean'),avg_discount=('avg_discount','mean'),promotion_frequency=('promotion_frequency','mean')).reset_index()
    return dict(summary=records(summary), profiles=records(P), silhouette=E['clustering']['silhouette_score'])

@app.get('/api/segment/{store}/{product}')
def assign(store:int,product:int):
    p=P[(P.store_id==store)&(P.product_id==product)]
    if p.empty: raise HTTPException(404,'No saved profile for this pair.')
    try: k=segment(p,models())
    except RuntimeError as ex: raise HTTPException(503,str(ex))
    return dict(cluster=k,name=CONFIG['cluster_names'][str(k)],recommendation=CONFIG['cluster_recommendations'][str(k)],profile=records(p)[0])

@app.get('/api/performance')
def performance():
    return dict(evaluation=E, regression_comparison=[dict(model='Dummy median',MAE=.705606,RMSE=1.330959,R2=-.099031),dict(model='7-day average',MAE=.406452,RMSE=.660656,R2=.729211),dict(model='Random Forest',MAE=.379968,RMSE=.625831,R2=.757007)], confusion=[[928,767],[285,820]], **{n:records(result(n)) for n in ['regression_importance','classification_importance','regression_fairness','classification_fairness','error_analysis']})

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('PORT','8000')),access_log=False)
