from pathlib import Path
import json
import numpy as np
import pandas as pd
from .common import HOUR, KEY, stamp, digest, write_json

OOF_KEY = ['fold_id', 'gap_days', 'location_id', 'hour_end']

def folds(root, include_holdout=False):
    c = json.loads((Path(root)/'configs/research_contract.json').read_text())
    result = []
    for regime, days in [('recent_2026',c['primary_validation_starts']), ('seasonal_2025',c['secondary_stress_starts'])]:
        for day in days:
            for gap in c['observation_gap_days_scenarios']:
                result.append({'fold_id':day, 'regime':regime, 'issue_time':stamp(day), 'gap_days':gap,
                    'observation_cutoff':stamp(day)-pd.Timedelta(days=gap)})
    if include_holdout:
        for gap in c['observation_gap_days_scenarios']:
            day = c['initial_model_selection_holdout_start']
            result.append({'fold_id':day,'regime':'selection_holdout','issue_time':stamp(day),
                'gap_days':gap,'observation_cutoff':stamp(day)-pd.Timedelta(days=gap)})
    return result

def targets_for_fold(canonical, fold):
    issue = fold['issue_time']
    v = canonical[(canonical.hour_end>issue)&(canonical.hour_end<=issue+48*HOUR)][KEY+['pm25']].copy()
    v = v.sort_values(KEY).rename(columns={'pm25':'target'}).reset_index(drop=True)
    for k in ['fold_id','regime','issue_time','gap_days','observation_cutoff']: v[k] = fold[k]
    v['horizon_hours'] = (v.hour_end-v.observation_cutoff)/HOUR
    return v

def history_at(frame, issue, cutoff, clean=True):
    h = frame[(frame.hour_end<=cutoff)&(frame.available_end<=issue)].copy()
    if clean: h = h[h.pm25.le(1000)]
    return h

def baseline_predict(history, query, issue, cutoff, model='hour_mean_7d'):
    hist = history_at(history,issue,cutoff)
    hist = hist[hist.hour_end>cutoff-pd.Timedelta(days=90)].copy()
    hist['hour'] = (hist.hour_end-HOUR).dt.hour
    pred = np.empty(len(query))
    for sid, ix in query.reset_index(drop=True).groupby('location_id').groups.items():
        h = hist[hist.location_id==sid].sort_values('hour_end')
        if h.empty: raise ValueError(f'No baseline history for {sid} at {cutoff}')
        mean = float(h.pm25.mean())
        if model == 'station_mean_90d': value = np.repeat(mean,len(ix))
        elif model == 'last_observed': value = np.repeat(h.pm25.iloc[-1],len(ix))
        elif model == 'recent_mean_1d':
            r = h[h.hour_end>cutoff-pd.Timedelta(days=1)].pm25.mean()
            value = np.repeat(r if np.isfinite(r) else mean,len(ix))
        elif model.startswith('hour_mean_'):
            days = int(model.split('_')[-1][:-1])
            mapping = h[h.hour_end>cutoff-pd.Timedelta(days=days)].groupby('hour').pm25.mean()
            value = (query.iloc[ix].hour_end-HOUR).dt.hour.map(mapping).fillna(mean).to_numpy()
        elif model == 'shrinkage':
            mapping = h[h.hour_end>cutoff-pd.Timedelta(days=28)].groupby('hour').pm25.mean()
            recent = h[h.hour_end>cutoff-pd.Timedelta(days=3)].pm25.mean()
            recent = recent if np.isfinite(recent) else mean
            shape = (query.iloc[ix].hour_end-HOUR).dt.hour.map(mapping).fillna(mean).to_numpy()
            value = .6*recent+.4*shape
        else: raise ValueError(model)
        pred[ix] = value
    return np.maximum(pred,0)

def score_table(oof):
    rows = []
    for keys in [['regime','gap_days'],['regime','gap_days','fold_id'],['regime','gap_days','location_id'],['regime','gap_days','fold_id','location_id']]:
        for key, frame in oof.groupby(keys,dropna=False):
            e = frame.prediction.to_numpy()-frame.target.to_numpy()
            row = dict(zip(keys,key if isinstance(key,tuple) else (key,)))
            upper = frame.target.to_numpy()>=100
            expected = (len(frame.fold_id.unique())*48*(1 if 'location_id' in keys else 4))
            row.update(scope='/'.join(keys),n=len(e),expected_station_hours=expected,coverage=len(e)/expected,
                rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(np.mean(e)),
                sse=float(np.sum(e**2)),upper_tail_n=int(upper.sum()),
                upper_tail_rmse=float(np.sqrt(np.mean(e[upper]**2))) if upper.any() else None)
            rows.append(row)
    return pd.DataFrame(rows)

def verify_oof(frame, canonical, selected_folds):
    if frame.duplicated(OOF_KEY).any(): raise ValueError('Duplicate OOF keys')
    expected = pd.concat([targets_for_fold(canonical,f) for f in selected_folds],ignore_index=True)
    a=frame.sort_values(OOF_KEY).reset_index(drop=True)
    b=expected.sort_values(OOF_KEY).reset_index(drop=True)
    if len(a)!=len(b) or not a[OOF_KEY].eq(b[OOF_KEY]).all().all(): raise ValueError('Incomplete or mismatched OOF grid')
    if not np.allclose(a.target,b.target,rtol=0,atol=1e-10): raise ValueError('Held-out targets changed')
    for col in ['issue_time','observation_cutoff','horizon_hours','regime']:
        if not a[col].eq(b[col]).all(): raise ValueError(f'OOF {col} mismatch')
    if not np.isfinite(a.prediction).all(): raise ValueError('Invalid OOF prediction')

def reference_audit(root,canonical):
    records=[]
    for model in ['station_mean_90d','last_observed','recent_mean_1d','hour_mean_7d','hour_mean_14d','hour_mean_28d']:
        for fold in folds(root):
            v=targets_for_fold(canonical,fold)
            v['prediction']=baseline_predict(canonical,v,fold['issue_time'],fold['observation_cutoff'],model)
            v['model']=model
            records.append(v)
    result=pd.concat(records,ignore_index=True)
    old=pd.read_csv(Path(root)/'data/raw/mumbai_research/work/analysis/reference_predictions.csv')
    old=old.rename(columns={'forecast_start':'fold_id'})
    old.hour_end=pd.to_datetime(old.hour_end,utc=True).dt.tz_convert('Asia/Kolkata')
    merged=result.merge(old[OOF_KEY+['model','prediction']],on=OOF_KEY+['model'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged)==len(result)==len(old)
    error=float(np.max(np.abs(merged.prediction_new-merged.prediction_old)))
    assert error<1e-8
    result.to_parquet(Path(root)/'reports/reference_predictions.parquet',index=False)
    score=pd.concat([score_table(g).assign(model=m) for m,g in result.groupby('model')],ignore_index=True)
    score.to_csv(Path(root)/'reports/reference_scores.csv',index=False)
    write_json(Path(root)/'reports/reference_verification.json',{'rows':len(result),'max_absolute_difference':error,'passed':True})
    return score[score.scope.eq('regime/gap_days')]
