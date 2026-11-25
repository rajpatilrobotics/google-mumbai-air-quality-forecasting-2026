"""Explicit CPU model experiments; chronological inner validation only."""
from pathlib import Path
import json
import pickle
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .common import HOUR,finite_prediction,write_json

class DirectModel:
    def __init__(self,config):
        self.config=config
        self.models={}
        self.fit_info=[]

    def _new(self,iterations):
        c=self.config
        if c['family']=='catboost':
            from catboost import CatBoostRegressor
            return CatBoostRegressor(iterations=iterations,depth=c.get('depth',6),learning_rate=c.get('learning_rate',.05),
                loss_function=c.get('loss','RMSE'),eval_metric='RMSE',l2_leaf_reg=8,random_seed=c.get('seed',42),
                thread_count=c.get('threads',4),verbose=False,allow_writing_files=False,task_type='CPU')
        if c['family']=='hist':
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(max_iter=iterations,learning_rate=.05,max_leaf_nodes=15,
                l2_regularization=10,min_samples_leaf=40,early_stopping=False,random_state=c.get('seed',42))
        raise ValueError(c['family'])

    def fit(self,X,meta,cutoff,issue):
        c=self.config
        allowed=(meta.hour_end<=cutoff)&(meta.available_end<=issue)
        if c.get('quality','drop1000')=='drop1000': allowed &= meta.target.le(1000)
        if c.get('train_days'): allowed &= meta.hour_end>cutoff-pd.Timedelta(days=c['train_days'])
        if c.get('train_start'): allowed &= meta.hour_end>=pd.Timestamp(c['train_start'],tz='Asia/Kolkata')
        groups=sorted(meta.location_id.unique()) if c.get('station_specific',False) else ['pooled']
        self.feature_names=list(X.columns)
        for group in groups:
            mask=allowed if group=='pooled' else allowed&meta.location_id.eq(group)
            ix=np.flatnonzero(mask)
            if len(ix)<300: raise ValueError(f'Too few training examples ({len(ix)}) for {group}')
            x=X.iloc[ix];m=meta.iloc[ix]
            y=m.target.to_numpy(dtype=float)
            prior=np.nan_to_num(x.shrinkage_prior.to_numpy(),nan=0) if c.get('residual') else np.zeros(len(ix))
            fit_y=y-prior
            weights=np.where(m.source.eq('zindi'),1.,c.get('external_weight',.5))
            if c.get('quality')=='downweight':weights*=np.where(y>1000,.001,1.)
            if c.get('decay_days'):weights*=np.exp2(-((cutoff-m.hour_end)/pd.Timedelta(days=1)).to_numpy()/c['decay_days'])
            split=cutoff-pd.Timedelta(days=28)
            # Earlier labels cannot reach the first inner validation origin's cutoff.
            train=m.hour_end.le(split-pd.Timedelta(days=5)).to_numpy()
            valid=(m.issue_time.ge(split)&m.hour_end.le(cutoff)).to_numpy()
            excluded_inner_extremes=int((valid & (y>1000)).sum()) if c.get('inner_quality_guard') else 0
            if c.get('inner_quality_guard'):valid &= y<=1000
            rounds=c.get('iterations',500)
            start=time.monotonic()
            with threadpool_limits(limits=c.get('threads',4)):
                if c['family']=='catboost' and train.sum()>=300 and valid.sum()>=100:
                    probe=self._new(rounds)
                    probe.fit(x.iloc[train],fit_y[train],sample_weight=weights[train],
                        eval_set=(x.iloc[valid],fit_y[valid]),early_stopping_rounds=50,verbose=False)
                    rounds=max(30,probe.get_best_iteration()+1)
                model=self._new(rounds)
                model.fit(x,fit_y,sample_weight=weights)
            self.models[str(group)]=model
            self.fit_info.append({'group':str(group),'rows':len(ix),'rounds':rounds,
                'max_label_end':str(m.hour_end.max()),'cutoff':str(cutoff),'seconds':time.monotonic()-start,
                'inner_split':str(split),'inner_extremes_excluded':excluded_inner_extremes,'outer_labels_used_for_early_stopping':False})
        return self

    def predict(self,X,query):
        if list(X.columns)!=self.feature_names:raise ValueError('Feature schema changed')
        with threadpool_limits(limits=self.config.get('threads',4)):
            if 'pooled' in self.models:pred=self.models['pooled'].predict(X)
            else:
                pred=np.empty(len(X))
                for sid in query.location_id.unique():
                    ix=np.flatnonzero(query.location_id.eq(sid))
                    pred[ix]=self.models[str(sid)].predict(X.iloc[ix])
        if self.config.get('residual'):pred+=np.nan_to_num(X.shrinkage_prior.to_numpy(),nan=0)
        return finite_prediction(pred)

    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        # The pickle is for locally generated models only. Never load untrusted run pickles.
        with open(path/'model.pkl','wb') as f:pickle.dump(self,f)
        for group,model in self.models.items():
            if self.config['family']=='catboost':model.save_model(str(path/f'{group}.cbm'))
        write_json(path/'fit.json',{'config':self.config,'features':self.feature_names,'fits':self.fit_info})

    @staticmethod
    def load_own(path):
        with open(Path(path)/'model.pkl','rb') as f:return pickle.load(f)
