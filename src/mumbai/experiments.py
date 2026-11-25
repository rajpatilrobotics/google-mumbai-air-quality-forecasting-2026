from .common import save_code_snapshot,resource_usage
from pathlib import Path
import json
import time
import shutil
import numpy as np
import pandas as pd
from .common import HOUR,KEY,stamp,digest,sha,write_json,environment,code_hash,finite_prediction
from .data import load
from .features import FeatureBuilder,make_training_table
from .validation import folds,targets_for_fold,baseline_predict,score_table,verify_oof
from .models import DirectModel

DEFAULT_ISSUE='2026-10-27T00:00:00+05:30'

def config_for(name,profile='full'):
    c={'name':name,'family':'catboost','dataset':'canonical','quality':'drop1000','seed':42,'threads':4,
        'iterations':600,'depth':6,'external_weight':.5,'day_stride':2,'hour_stride':3,'events':False,
        'gaps':[0,1,3,5],'forecast_issue':DEFAULT_ISSUE,'prediction_gap_days':3,'max_horizon':168}
    variants={
        'cat_canonical':{},'cat_augmented':{'dataset':'augmented'},
        'hist_augmented':{'dataset':'augmented','family':'hist','iterations':220},
        'cat_raw_labels':{'quality':'raw'},
        'cat_robust':{'dataset':'augmented','quality':'downweight','loss':'Huber:delta=25'},
        'cat_events':{'dataset':'augmented','events':True},
        'cat_recent':{'dataset':'augmented','train_days':365,'decay_days':180},
        'cat_residual':{'dataset':'augmented','residual':True},
        'cat_station':{'dataset':'augmented','station_specific':True,'depth':5},
        'cat_weather':{'dataset':'augmented','weather':True,'train_start':'2026-04-03','train_days':220},
        'cat_weather_control':{'dataset':'augmented','weather_control':True,'train_start':'2026-04-03','train_days':220},
        'hour_mean_7d':{'family':'baseline'},'hour_mean_28d':{'family':'baseline'},'shrinkage':{'family':'baseline'},
    }
    if name not in variants:raise ValueError(name)
    c.update(variants[name])
    if profile=='quick':c.update(iterations=180,day_stride=3,hour_stride=4,gaps=[3])
    elif profile=='smoke':c.update(iterations=35,day_stride=7,hour_stride=6,gaps=[3],fold_limit=1)
    elif profile!='full':raise ValueError(profile)
    c['profile']=profile
    return c

def training_table(root,data,config,cache_dir):
    signature={k:config.get(k) for k in ['dataset','day_stride','hour_stride','quality','events','gaps','weather']}
    signature['data_hash']=json.loads((Path(root)/'data/processed/data_manifest.json').read_text())['data_hash']
    signature['code_hash']=code_hash(Path(root))
    if config.get('weather'):
        from .weather import WeatherCache
        signature['weather_hashes']=WeatherCache(Path(root)/'data/weather').hashes()
    key=digest(signature)[:16];path=Path(cache_dir)/key;path.mkdir(parents=True,exist_ok=True)
    if (path/'X.parquet').exists() and (path/'meta.parquet').exists():
        return pd.read_parquet(path/'X.parquet'),pd.read_parquet(path/'meta.parquet')
    print('Building cutoff-safe training examples:',signature['dataset'],flush=True)
    X,meta=make_training_table(data[config['dataset']],gaps=config['gaps'],day_stride=config['day_stride'],
        hour_stride=config['hour_stride'],clean=config['quality']!='raw',events=config.get('events',False))
    if config.get('weather'):
        from .weather import WeatherCache
        weather=WeatherCache(Path(root)/'data/weather')
        wx=weather.for_rows(meta)
        eligible=meta.issue_time.ge(stamp('2026-04-03'))
        coverage=float(wx.loc[eligible,'wx_missing'].eq(0).mean())
        if coverage<.90:raise ValueError(f'Issued weather training coverage {coverage:.1%}; run acquisition first and inspect failed requests')
        X=pd.concat([X,wx],axis=1)
    X.to_parquet(path/'X.parquet',index=False);meta.to_parquet(path/'meta.parquet',index=False)
    write_json(path/'signature.json',signature)
    print(f'Training table: {len(X):,} rows, {len(X.columns)} features',flush=True)
    return X,meta

def add_weather(root,x,query,issue):
    from .weather import WeatherCache
    rows=query.copy();rows['issue_time']=issue
    wx=WeatherCache(Path(root)/'data/weather').for_rows(rows)
    if wx.wx_missing.ne(0).any():raise ValueError(f'Missing issued weather for prediction origin {issue}; acquire its exact run')
    return pd.concat([x,wx],axis=1)

def prediction_schedule(test,observations,config):
    asof=stamp(config['forecast_issue'])
    now=pd.Timestamp.now(tz='Asia/Kolkata')
    if asof>now or asof>stamp('2026-11-10 23:59:59'):raise ValueError('Issue time must have occurred and precede the deadline')
    starts=[stamp(x) for x in ['2026-10-22','2026-10-27','2026-11-01','2026-11-05','2026-11-11']]
    rows=test[['ID']+KEY].copy()
    issue=[];cutoffs=[];cutoff_cache={}
    for end in rows.hour_end:
        start=end-HOUR
        matches=[s for s in starts if s<=start<s+48*HOUR]
        requested=min(matches[0] if matches else start.normalize(),asof)
        issue.append(requested)
        if requested not in cutoff_cache:
            available=observations[(observations.hour_end<=requested)&(observations.available_end<=requested)]
            if available.empty:raise ValueError(f'No available observations at {requested}')
            last=available.hour_end.max()
            cutoff_cache[requested]=min(requested-pd.Timedelta(days=config['prediction_gap_days']),last).floor('h')
        cutoffs.append(cutoff_cache[requested])
    rows['issue_time']=issue;rows['observation_cutoff']=cutoffs
    rows['horizon_hours']=(rows.hour_end-rows.observation_cutoff)/HOUR
    return rows

def run_experiment(root,run_dir,config,include_holdout=False,generate_test=True):
    root=Path(root);run=Path(run_dir);run.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();data=load(root)
    manifest_data=json.loads((root/'data/processed/data_manifest.json').read_text())
    selected=[f for f in folds(root,include_holdout) if f['gap_days'] in config['gaps']]
    if config.get('fold_limit'):selected=selected[:config['fold_limit']]
    schedule=prediction_schedule(data['test'],data['augmented'],config)
    manifest={'run_id':run.name,'model_id':config['name'],'data_hash':manifest_data['data_hash'],
        'fold_hash':digest(selected),'code_hash':code_hash(root),'config':config,'environment':environment(),
        'test_schedule_hash':digest(schedule.astype(str).to_dict('records')),'folds':selected,
        'availability_policy':manifest_data['availability_policy'],'status':'running'}
    signature=digest({k:manifest[k] for k in ['data_hash','fold_hash','code_hash','config','test_schedule_hash']})
    if config.get('weather'):
        from .weather import WeatherCache
        signature=digest([signature,WeatherCache(root/'data/weather').hashes()])
    manifest['signature']=signature
    if config.get('weather'):
        from .weather import WeatherCache
        manifest['weather_hashes']=WeatherCache(root/'data/weather').hashes()
    mp=run/'run_manifest.json'
    if mp.exists() and json.loads(mp.read_text())['signature']!=signature:
        raise ValueError('Run folder contains a different configuration/code/data. Choose a new RUN_ID.')
    manifest['code_snapshot_sha256']=save_code_snapshot(root,run/'source_code.zip')
    write_json(mp,manifest)
    hist=data[config['dataset']]
    builder=FeatureBuilder(hist,clean=config['quality']!='raw',events=config.get('events',False))
    is_tree=config['family']!='baseline'
    if is_tree:X,meta=training_table(root,data,config,run.parent/'feature_cache')
    pieces=[]
    for index,fold in enumerate(selected):
        checkpoint=run/'folds'/f"{fold['fold_id']}_gap{fold['gap_days']}.parquet"
        if checkpoint.exists():pieces.append(pd.read_parquet(checkpoint));continue
        print(f"[{index+1}/{len(selected)}] {config['name']} {fold['fold_id']} gap={fold['gap_days']}",flush=True)
        v=targets_for_fold(data['canonical'],fold)
        issue,cutoff=fold['issue_time'],fold['observation_cutoff']
        weather_fallback=(config.get('weather') or config.get('weather_control')) and issue<stamp('2026-05-15')
        if not is_tree or weather_fallback:
            v['prediction']=baseline_predict(hist,v,issue,cutoff,config['name'] if not is_tree else 'hour_mean_7d')
            v['prediction_path']='weather_unavailable_baseline' if weather_fallback else 'baseline'
        else:
            model=DirectModel(config).fit(X,meta,cutoff,issue)
            x=builder.at(v,issue,cutoff)
            if config.get('weather'):x=add_weather(root,x,v,issue)
            v['prediction']=model.predict(x,v)
            folder=run/'models'/checkpoint.stem;model.save(folder)
            repeated=DirectModel.load_own(folder).predict(x,v)
            assert np.allclose(v.prediction,repeated,rtol=0,atol=1e-10)
            v['prediction_path']='direct_model'
        v['run_id']=run.name;v['model_id']=config['name']
        checkpoint.parent.mkdir(parents=True,exist_ok=True);v.to_parquet(checkpoint,index=False)
        pieces.append(v)
    oof=pd.concat(pieces,ignore_index=True)
    verify_oof(oof,data['canonical'],selected)
    oof.to_csv(run/'oof_predictions.csv',index=False)
    oof.to_parquet(run/'oof_predictions.parquet',index=False)
    scores=score_table(oof);scores.to_csv(run/'fold_scores.csv',index=False)
    if generate_test:
        predict_test(root,run,config,data,hist,builder,schedule,X if is_tree else None,meta if is_tree else None)
    manifest.update(status='complete',elapsed_seconds=time.monotonic()-start,resources=resource_usage(),
        artifacts={p.name:sha(p) for p in run.glob('*.csv')},
        test_forecast_status='Provisional snapshot forecast; refit with final released data before the deadline.',
        reproduction_tolerance='CPU saved-model predictions absolute tolerance 1e-10; retraining tested separately.')
    write_json(mp,manifest)
    print(scores[scores.scope.eq('regime/gap_days')][['regime','gap_days','n','rmse','mae']].to_string(index=False),flush=True)
    return run

def predict_test(root,run,config,data,hist,builder,schedule,X=None,meta=None):
    is_tree=config['family']!='baseline'
    forecasts=[]
    for (issue,cutoff),v in schedule.groupby(['issue_time','observation_cutoff'],sort=True):
        v=v.copy().reset_index(drop=True)
        from .validation import history_at
        recent=history_at(hist,issue,cutoff,clean=config.get('quality')!='raw')
        latest=recent.groupby('location_id').hour_end.max()
        v['latest_observation_end']=v.location_id.map(latest)
        v['input_age_at_issue_hours']=(issue-v.latest_observation_end)/HOUR
        baseline=baseline_predict(hist,v,issue,cutoff,config['name'] if not is_tree else 'hour_mean_28d')
        usable=v.horizon_hours.le(config['max_horizon']) & v.hour_end.le(issue+72*HOUR)
        v['prediction']=baseline;v['prediction_path']='long_horizon_baseline' if is_tree else 'baseline'
        if is_tree and usable.any():
            model=DirectModel(config).fit(X,meta,cutoff,issue)
            q=v.loc[usable].reset_index(drop=True)
            x=builder.at(q,issue,cutoff)
            if config.get('weather'):x=add_weather(root,x,q,issue)
            pred=model.predict(x,q)
            v.loc[usable,'prediction']=pred
            v.loc[usable,'prediction_path']='direct_model'
            model.save(run/'models'/f"test_{issue.strftime('%Y%m%dT%H%M')}_{cutoff.strftime('%Y%m%dT%H%M')}")
        forecasts.append(v)
    forecast=pd.concat(forecasts,ignore_index=True)
    ordered=data['test'][['ID']].merge(forecast,on='ID',validate='one_to_one',how='left')
    submission=pd.DataFrame({'ID':ordered.ID,'Target':finite_prediction(ordered.prediction)})
    validate_submission(submission,data['test'].ID)
    submission.to_csv(run/'test_predictions.csv',index=False)
    ordered.to_csv(run/'test_prediction_metadata.csv',index=False)

def validate_submission(frame,ids):
    if list(frame.columns)!=['ID','Target']:raise ValueError('Submission needs exactly ID,Target')
    if len(frame)!=2592 or not frame.ID.reset_index(drop=True).equals(ids.reset_index(drop=True)):raise ValueError('Submission IDs/order mismatch')
    if not frame.ID.is_unique or not np.isfinite(frame.Target).all() or frame.Target.lt(0).any():raise ValueError('Invalid submission values')

def archive_run(run):
    run=Path(run)
    return Path(shutil.make_archive(str(run),'zip',root_dir=run.parent,base_dir=run.name))
