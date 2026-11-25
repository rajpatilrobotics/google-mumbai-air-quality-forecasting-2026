"""Direct Chronos-2 adapter; real model execution belongs on manual Kaggle GPU."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from .common import STATIONS,HOUR,stamp,digest,sha,write_json,environment,code_hash,finite_prediction
from .data import load
from .validation import history_at,folds,targets_for_fold,verify_oof,score_table,baseline_predict
from .experiments import prediction_schedule,validate_submission,DEFAULT_ISSUE

from .common import save_code_snapshot,resource_usage

MODEL_ID='amazon/chronos-2'
REVISION='29ec3766d36d6f73f0696f85560a422f50e8498c'

def calendar_covariates(df):
    out=df.copy();hour=(out.timestamp-pd.Timedelta(hours=1)).dt.hour
    out['hour_sin']=np.sin(2*np.pi*hour/24);out['hour_cos']=np.cos(2*np.pi*hour/24)
    out['weekday']=(out.timestamp-pd.Timedelta(hours=1)).dt.dayofweek.astype(float)
    return out

def context_frames(history,issue,cutoff,prediction_length,context_length=336,calendar=False):
    h=history_at(history,issue,cutoff)
    # Keep missing hours and trailing gaps as NaN. Prediction starts strictly after C.
    index=pd.date_range(end=cutoff,periods=context_length,freq='h')
    future_index=pd.date_range(start=cutoff+HOUR,periods=prediction_length,freq='h')
    past=[];future=[]
    for sid in sorted(STATIONS):
        s=h[h.location_id.eq(sid)].set_index('hour_end').pm25.reindex(index)
        if s.notna().sum()<24:raise ValueError(f'Insufficient Chronos context for {sid}')
        past.append(pd.DataFrame({'item_id':str(sid),'timestamp':index.tz_localize(None),'target':s.to_numpy(dtype='float32')}))
        future.append(pd.DataFrame({'item_id':str(sid),'timestamp':future_index.tz_localize(None)}))
    past=pd.concat(past,ignore_index=True);future=pd.concat(future,ignore_index=True)
    if calendar:past=calendar_covariates(past);future=calendar_covariates(future)
    return past,future

class ChronosForecaster:
    def __init__(self,config,pipeline=None):
        self.config=config
        if pipeline is None:
            import torch
            from chronos import Chronos2Pipeline
            if not torch.cuda.is_available():raise RuntimeError('Select GPU in Kaggle. Real Chronos inference is not run on the laptop by default.')
            torch.set_num_threads(4);torch.manual_seed(config.get('seed',42))
            # Float32 is safe on T4; no assumption of native bfloat16 support.
            self.pipeline=Chronos2Pipeline.from_pretrained(MODEL_ID,revision=REVISION,device_map='cuda:0',torch_dtype=torch.float32)
        else:self.pipeline=pipeline

    def predict(self,history,query,issue,cutoff):
        horizon=int(np.ceil(((query.hour_end.max()-cutoff)/HOUR)))
        if horizon>self.config.get('max_horizon',168):raise ValueError('Use explicit baseline beyond admitted model horizon')
        past,future=context_frames(history,issue,cutoff,horizon,self.config.get('context_length',336),self.config.get('calendar',False))
        pred=self.pipeline.predict_df(past,future_df=future if self.config.get('calendar') else None,
            prediction_length=horizon,context_length=self.config.get('context_length',336),batch_size=4,
            quantile_levels=[.1,.2,.3,.4,.5,.6,.7,.8,.9],cross_learning=self.config.get('cross_learning',False),freq='h')
        # The package's `predictions` column is the median, not an arithmetic mean.
        if self.config.get('point','median')=='quantile_average':
            pred['point']=pred[[str(x/10) for x in range(1,10)]].mean(axis=1)
        else:pred['point']=pred['predictions']
        pred['location_id']=pd.to_numeric(pred.item_id).astype(int)
        pred['hour_end']=pd.to_datetime(pred.timestamp).dt.tz_localize('Asia/Kolkata')
        aligned=query[['location_id','hour_end']].merge(pred[['location_id','hour_end','point']],on=['location_id','hour_end'],how='left',validate='one_to_one')
        return finite_prediction(aligned.point)

def chronos_config(name='chronos_uni336',profile='full'):
    c={'name':name,'family':'chronos','dataset':'augmented','gaps':[0,1,3,5],'forecast_issue':DEFAULT_ISSUE,
        'prediction_gap_days':3,'max_horizon':168,'context_length':336,'calendar':False,'cross_learning':False,
        'point':'median','seed':42,'model_id':MODEL_ID,'model_revision':REVISION,'profile':profile}
    variants={'chronos_uni336':{},'chronos_multi720':{'context_length':720,'cross_learning':True},
        'chronos_calendar336':{'calendar':True,'cross_learning':True},'chronos_mean336':{'point':'quantile_average'}}
    c.update(variants[name])
    if profile=='smoke':c.update(gaps=[3],fold_limit=1,context_length=168)
    elif profile=='quick':c.update(gaps=[3])
    return c

def run_chronos(root,run_dir,config):
    root=Path(root);out=Path(run_dir);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    data=load(root);hist=data[config['dataset']]
    selected=[f for f in folds(root) if f['gap_days'] in config['gaps']]
    if config.get('fold_limit'):selected=selected[:config['fold_limit']]
    schedule=prediction_schedule(data['test'],data['augmented'],config)
    dm=json.loads((root/'data/processed/data_manifest.json').read_text())
    manifest={'run_id':out.name,'model_id':config['name'],'data_hash':dm['data_hash'],'fold_hash':digest(selected),
        'folds':selected,'config':config,'code_hash':code_hash(root),'environment':environment(),
        'test_schedule_hash':digest(schedule.astype(str).to_dict('records')),'status':'running',
        'availability_policy':dm['availability_policy'],'model_revision':REVISION,'gpu_execution':'real'}
    manifest['signature']=digest({k:manifest[k] for k in ['data_hash','fold_hash','config','code_hash','test_schedule_hash']})
    mp=out/'run_manifest.json'
    if mp.exists() and json.loads(mp.read_text())['signature']!=manifest['signature']:raise ValueError('Choose a fresh RUN_ID for changed inputs/configuration')
    manifest['code_snapshot_sha256']=save_code_snapshot(root,out/'source_code.zip')
    write_json(mp,manifest)
    model=ChronosForecaster(config)
    import torch
    manifest['gpu']={'name':torch.cuda.get_device_name(0),'cuda_runtime':torch.version.cuda,'dtype':'float32','device':'cuda:0'}
    pieces=[]
    for i,f in enumerate(selected):
        path=out/'folds'/f"{f['fold_id']}_gap{f['gap_days']}.parquet"
        if path.exists():pieces.append(pd.read_parquet(path));continue
        print(f'Chronos fold {i+1}/{len(selected)}: {f["fold_id"]}, gap {f["gap_days"]}',flush=True)
        v=targets_for_fold(data['canonical'],f)
        v['prediction']=model.predict(hist,v,f['issue_time'],f['observation_cutoff'])
        v['run_id']=out.name;v['model_id']=config['name'];v['prediction_path']='chronos'
        path.parent.mkdir(parents=True,exist_ok=True);v.to_parquet(path,index=False);pieces.append(v)
    oof=pd.concat(pieces,ignore_index=True);verify_oof(oof,data['canonical'],selected)
    oof.to_csv(out/'oof_predictions.csv',index=False);score_table(oof).to_csv(out/'fold_scores.csv',index=False)
    records=[]
    for (issue,cutoff),v in schedule.groupby(['issue_time','observation_cutoff']):
        v=v.copy().reset_index(drop=True);usable=v.horizon_hours.le(config['max_horizon']) & v.hour_end.le(issue+72*HOUR)
        v['prediction']=baseline_predict(hist,v,issue,cutoff,'hour_mean_28d');v['prediction_path']='long_horizon_baseline'
        if usable.any():v.loc[usable,'prediction']=model.predict(hist,v[usable],issue,cutoff);v.loc[usable,'prediction_path']='chronos'
        records.append(v)
    detail=data['test'][['ID']].merge(pd.concat(records),on='ID',validate='one_to_one')
    sub=pd.DataFrame({'ID':detail.ID,'Target':detail.prediction});validate_submission(sub,data['test'].ID)
    sub.to_csv(out/'test_predictions.csv',index=False);detail.to_csv(out/'test_prediction_metadata.csv',index=False)
    manifest.update(status='complete',elapsed_seconds=time.monotonic()-start,resources=resource_usage(),artifacts={p.name:sha(p) for p in out.glob('*.csv')})
    write_json(mp,manifest)
    return out
