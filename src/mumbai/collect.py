"""Strict collection and coarse convex blends, with later origins for assessment."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
from .common import sha,digest,write_json,stamp
from .data import load
from .validation import OOF_KEY,verify_oof,score_table
from .experiments import validate_submission

TIME_COLUMNS=['hour_end','issue_time','observation_cutoff']

def read_run(path):
    path=Path(path)
    manifest=json.loads((path/'run_manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError(f'Incomplete run: {path}')
    for name,expected in manifest['artifacts'].items():
        if sha(path/name)!=expected:raise ValueError(f'Run artifact changed: {path/name}')
    if not (path/'test_predictions.csv').exists():raise ValueError('Run has no full test predictions')
    frame=pd.read_csv(path/'oof_predictions.csv')
    for col in TIME_COLUMNS:frame[col]=pd.to_datetime(frame[col],utc=True).dt.tz_convert('Asia/Kolkata')
    test=pd.read_csv(path/'test_predictions.csv',dtype={'ID':str})
    return manifest,frame.sort_values(OOF_KEY).reset_index(drop=True),test

def collect(root,paths,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=load(root);data_hash=json.loads((root/'data/processed/data_manifest.json').read_text())['data_hash']
    runs=[read_run(p) for p in paths]
    if not runs:raise ValueError('Attach at least one completed run ZIP/folder')
    if len({m['run_id'] for m,_,_ in runs})!=len(runs):raise ValueError('Duplicate run IDs')
    m0,base,test0=runs[0]
    for m,o,t in runs:
        for key in ['data_hash','fold_hash','test_schedule_hash']:
            if m[key]!=m0[key]:raise ValueError(f'Incompatible {key}: {m["run_id"]}')
        if m['data_hash']!=data_hash:raise ValueError('Run uses a different input snapshot')
        fs=[]
        for f in m['folds']:
            f=f.copy()
            for k in ['issue_time','observation_cutoff']:f[k]=stamp(f[k])
            fs.append(f)
        verify_oof(o,data['canonical'],fs)
        if not o[OOF_KEY].eq(base[OOF_KEY]).all().all():raise ValueError('Different OOF row order/keys')
        if not np.allclose(o.target,base.target,atol=1e-10,rtol=0):raise ValueError('Different OOF labels')
        validate_submission(t,data['test'].ID)
    preds=np.column_stack([o.prediction.to_numpy() for _,o,_ in runs])
    y=base.target.to_numpy()
    selection_gap=int(m0['config']['prediction_gap_days'])
    if selection_gap not in set(base.gap_days):raise ValueError('Prediction gap is absent from validation scenarios')
    recent=(base.regime.eq('recent_2026') & base.gap_days.eq(selection_gap)).to_numpy()
    late=(recent&base.fold_id.ge('2026-09-30').to_numpy())
    early=recent&~late
    seasonal=(base.regime.eq('seasonal_2025') & base.gap_days.eq(selection_gap)).to_numpy()
    if not early.any() or not late.any() or not seasonal.any():raise ValueError('Collection requires full recent and seasonal folds, not smoke runs')
    # Normalizers are fixed reference forecasts, never fitted to candidate residuals.
    from .validation import baseline_predict
    ref=np.empty(len(base));ref7=np.empty(len(base))
    for (issue,cutoff),ix in base.groupby(['issue_time','observation_cutoff']).groups.items():
        ref[ix]=baseline_predict(data['canonical'],base.iloc[ix],issue,cutoff,'hour_mean_28d')
        ref7[ix]=baseline_predict(data['canonical'],base.iloc[ix],issue,cutoff,'hour_mean_7d')
    def rmse(v,mask):return float(np.sqrt(np.mean((v[mask]-y[mask])**2)))
    recent_norm=rmse(ref,early);seasonal_norm=rmse(ref,seasonal)
    n=len(runs);weights=list(np.eye(n))
    for i,j in combinations(range(n),2):
        for w in [.25,.5,.75]:
            a=np.zeros(n);a[i]=w;a[j]=1-w;weights.append(a)
    table=[]
    for i,w in enumerate(weights):
        p=preds@w
        r,s=rmse(p,early),rmse(p,seasonal)
        # Fixed before experiments: recent plus seasonal, with an event-failure guard.
        utility=.7*r/recent_norm+.3*s/seasonal_norm
        table.append({'candidate':i,'early_recent_rmse':r,'seasonal_rmse':s,'selection_utility':utility,
            'passes_seasonal_guard':s<=1.20*seasonal_norm,'weights':json.dumps(w.tolist())})
    board=pd.DataFrame(table)
    admissible=board[board.passes_seasonal_guard]
    if admissible.empty:raise ValueError('No candidate passes the predeclared seasonal guard; include the 28-day reference')
    chosen=int(admissible.sort_values('selection_utility').iloc[0].candidate)
    w=weights[chosen];prediction=preds@w
    board.to_csv(out/'calibration_candidates.csv',index=False)
    base=base.copy();base['prediction']=prediction
    base.to_csv(out/'ensemble_oof.csv',index=False)
    score_table(base).to_csv(out/'ensemble_scores.csv',index=False)
    pd.DataFrame(np.corrcoef((preds-y[:,None]).T),index=[m['run_id'] for m,_,_ in runs],columns=[m['run_id'] for m,_,_ in runs]).to_csv(out/'residual_correlations.csv')
    test=test0.copy();test.Target=np.column_stack([t.Target.to_numpy() for _,_,t in runs])@w
    validate_submission(test,data['test'].ID);test.to_csv(out/'submission_provisional.csv',index=False)
    selection={'method':'At most two models; weights in 0.25 increments; select on first five recent origins plus seasonal stress only',
        'utility':'0.7 * early_recent_RMSE / reference28_recent + 0.3 * seasonal_RMSE / reference28_seasonal',
        'seasonal_guard':'RMSE <= 1.20 * reference28 seasonal RMSE',
        'data_hash':data_hash,'fold_hash':m0['fold_hash'],'test_schedule_hash':m0['test_schedule_hash'],
        'components':[{'run_id':m['run_id'],'weight':float(weight),'config':m['config'],'path':str(path)} for path,(m,_,_),weight in zip(paths,runs,w) if weight>0],
        'selection_gap_days':selection_gap,
        'promotion_status':'passed_later_reference_check' if rmse(prediction,late)<min(rmse(ref7,late),rmse(ref,late)) else 'not_promoted_later_reference_failure',
        'later_assessment_rmse':rmse(prediction,late),'later_reference7_rmse':rmse(ref7,late),'later_reference28_rmse':rmse(ref,late),
        'initial_holdout_2026_10_20':'untouched by collector; evaluate once after narrowing',
        'submission_sha256':sha(out/'submission_provisional.csv'),'forecast_issue':m0['config']['forecast_issue'],
        'warning':'Forecast is provisional until final released history and actual issue-time inputs are supplied.'}
    write_json(out/'selection.json',selection)
    single=[]
    for i,(m,o,t) in enumerate(runs):
        single.append({'run_id':m['run_id'],'early_recent_rmse':rmse(preds[:,i],early),'later_recent_rmse':rmse(preds[:,i],late),
            'seasonal_rmse':rmse(preds[:,i],seasonal),'pooled_recent_rmse':rmse(preds[:,i],recent)})
    pd.DataFrame(single).to_csv(out/'model_comparison.csv',index=False)
    print(json.dumps({k:selection[k] for k in ['promotion_status','later_assessment_rmse','later_reference7_rmse','components']},indent=2),flush=True)
    return selection
