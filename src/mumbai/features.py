"""Bounded direct examples with information frozen at each historical origin."""
import warnings
import numpy as np
import pandas as pd
from .common import HOUR, STATIONS, stamp

EVENTS={2024:'2024-11-01',2025:'2025-10-20',2026:'2026-11-08'}

class FeatureBuilder:
    def __init__(self,history,clean=True,events=False):
        self.history=history
        self.clean=clean
        self.events=events
        self.series={}
        for sid in STATIONS:
            h=history[history.location_id.eq(sid)].sort_values('hour_end').copy()
            idx=pd.date_range(h.hour_end.min(),h.hour_end.max(),freq='h')
            g=h.set_index('hour_end').reindex(idx)
            vals=g.pm25.to_numpy(dtype=float)
            if clean: vals=np.where(vals>1000,np.nan,vals)
            self.series[sid]=(idx,vals,pd.DatetimeIndex(g.available_end).asi8)

    def at(self,query,issue,cutoff):
        query=query.reset_index(drop=True)
        summaries={}; shapes={}; stats=[]
        for sid,(idx,values,available) in self.series.items():
            stop=idx.searchsorted(cutoff,side='right')
            start=max(0,stop-24*400)
            y=values[start:stop].copy(); ts=idx[start:stop]
            y[available[start:stop]>issue.value]=np.nan
            end_hours=(ts-HOUR).hour.to_numpy()
            valid=np.flatnonzero(np.isfinite(y))
            if not len(valid): raise ValueError(f'No usable input for station {sid} at {cutoff}')
            d={'last':float(y[valid[-1]]),'age_hours':float((cutoff-ts[valid[-1]])/HOUR)}
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                for width in [6,12,24,48,72,168,336,672,2160]:
                    recent=y[ts>cutoff-width*HOUR]
                    d[f'mean_{width}']=float(np.nanmean(recent)) if len(recent) else np.nan
                    d[f'std_{width}']=float(np.nanstd(recent)) if len(recent) else np.nan
                    d[f'coverage_{width}']=float(np.isfinite(recent).sum()/width)
                for width in [24,168,672]:
                    recent=y[ts>cutoff-width*HOUR]
                    d[f'median_{width}']=float(np.nanmedian(recent)) if len(recent) else np.nan
                for lag in [0,1,6,12,24,48,72,168]:
                    target=cutoff-lag*HOUR
                    loc=ts.searchsorted(target)
                    d[f'lag_{lag}']=float(y[loc]) if loc<len(ts) and ts[loc]==target else np.nan
                for days in [7,14,28,90,365]:
                    mask=ts>cutoff-pd.Timedelta(days=days)
                    shapes[(sid,days)]=np.array([np.nanmean(y[mask&(end_hours==hour)]) for hour in range(24)])
            d['trend_24_168']=d['mean_24']-d['mean_168']
            summaries[sid]=d
            stats.append([d['mean_24'],d['mean_168']])
        regional=np.array([np.nanmean(col) if np.isfinite(col).any() else np.nan for col in np.array(stats).T])
        X=pd.DataFrame([summaries[sid] for sid in query.location_id])
        ts=query.hour_end-HOUR
        hour=ts.dt.hour.to_numpy()
        doy=ts.dt.dayofyear.to_numpy()
        X['hour']=hour
        X['hour_sin']=np.sin(2*np.pi*hour/24);X['hour_cos']=np.cos(2*np.pi*hour/24)
        X['weekday']=ts.dt.dayofweek.to_numpy()
        X['month']=ts.dt.month.to_numpy()
        X['year_progress_sin']=np.sin(2*np.pi*doy/365.25);X['year_progress_cos']=np.cos(2*np.pi*doy/365.25)
        X['horizon_hours']=((query.hour_end-cutoff)/HOUR).to_numpy()
        X['gap_hours']=(issue-cutoff)/HOUR
        for sid in sorted(STATIONS): X[f'station_{sid}']=(query.location_id==sid).astype(int).to_numpy()
        for days in [7,14,28,90,365]:
            X[f'hour_mean_{days}d']=[shapes[(sid,days)][hh] for sid,hh in zip(query.location_id,hour)]
        X['regional_24']=regional[0];X['regional_168']=regional[1]
        X['station_vs_region']=X.mean_24-regional[0]
        X['target_input_age']=X.horizon_hours+X.age_hours
        X['shrinkage_prior']=.6*X.mean_72+.4*X.hour_mean_28d
        if self.events:
            dates=[stamp(EVENTS.get(t.year,f'{t.year}-11-01')) for t in ts]
            distance=np.array([(t-d).total_seconds()/86400 for t,d in zip(ts,dates)])
            X['event_distance_days']=np.clip(distance,-30,30)
            X['event_decay_after']=np.where((distance>=0)&(distance<=10),np.exp(-distance/3),0)
            X['festival_evening']=((distance>=-1)&(distance<3)&(hour>=18)).astype(int)
        return X.astype('float32')

def make_training_table(history, gaps=(0,1,3,5), day_stride=2, hour_stride=3, clean=True, events=False, start_date=None):
    builder=FeatureBuilder(history,clean=clean,events=events)
    first=max(history.groupby('location_id').hour_end.min())+pd.Timedelta(days=35)
    if start_date is not None: first=max(first,stamp(start_date))
    last=history.hour_end.max().normalize()
    origins=pd.date_range(first.normalize(),last,freq=f'{day_stride}D')
    features=[];meta=[]
    for i,issue in enumerate(origins):
        # Rotate the sampled hours: all 24 clock hours appear even with stride=3.
        offsets=np.arange(1+(i%hour_stride),73,hour_stride)
        ends=issue+pd.to_timedelta(offsets,unit='h')
        rows=history[history.hour_end.isin(ends)][['location_id','hour_end','pm25','source','available_end']].copy()
        if rows.empty: continue
        for gap in gaps:
            cutoff=issue-pd.Timedelta(days=gap)
            x=builder.at(rows,issue,cutoff)
            r=rows.reset_index(drop=True).rename(columns={'pm25':'target'})
            r['issue_time']=issue;r['observation_cutoff']=cutoff;r['gap_days']=gap
            features.append(x);meta.append(r)
    if not meta: raise ValueError('No direct training examples')
    return pd.concat(features,ignore_index=True),pd.concat(meta,ignore_index=True)
