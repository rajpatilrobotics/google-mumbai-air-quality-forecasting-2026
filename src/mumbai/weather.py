"""Public issued-run weather cache. No retrospective analysis substitution."""
from pathlib import Path
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from .common import HOUR,stamp,sha,digest,write_json

ENDPOINT='https://single-runs-api.open-meteo.com/v1/forecast'
VARIABLES=['temperature_2m','relative_humidity_2m','wind_speed_10m','wind_direction_10m','precipitation','boundary_layer_height']
DELIVERY_HOURS=8
# A shared city forecast at Malad is deliberate; station effects remain in the pollution model.
LAT,LON=19.19709,72.82204
FEATURES=['wx_temperature','wx_humidity','wx_wind_u','wx_wind_v','wx_rain','wx_blh','wx_ventilation','wx_run_age','wx_missing']

def run_for_issue(issue):
    return (stamp(issue).tz_convert('UTC')-DELIVERY_HOURS*HOUR).floor('6h')

def cache_key(issue,model='gfs_global'):
    return model+'_'+run_for_issue(issue).strftime('%Y%m%dT%H%M')

def fetch_run(cache,issue,model='gfs_global',retries=3):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    issue=stamp(issue);run=run_for_issue(issue)
    if run<stamp('2026-04-02').tz_convert('UTC'):raise ValueError('Operational archive not admitted before 2026-04-02')
    if issue>pd.Timestamp.now(tz='Asia/Kolkata'):raise ValueError('Cannot fetch a future issue time')
    raw_path=cache/(cache_key(issue,model)+'.json')
    meta_path=raw_path.with_suffix('.meta.json')
    if meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if sha(raw_path)!=meta['response_sha256']:raise ValueError('Weather response hash mismatch')
        return meta
    params={'latitude':LAT,'longitude':LON,'models':model,'run':run.strftime('%Y-%m-%dT%H:%M'),
        'timezone':'UTC','timeformat':'unixtime','forecast_days':4,'wind_speed_unit':'ms','hourly':','.join(VARIABLES)}
    url=ENDPOINT+'?'+urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url,timeout=60) as response: raw=response.read()
            obj=json.loads(raw)
            if obj.get('error'):raise ValueError(obj)
            if len(obj.get('hourly',{}).get('time',[]))<48:raise ValueError('Incomplete forecast horizon')
            break
        except Exception:
            if attempt==retries-1:raise
            time.sleep(2**attempt)
    raw_path.write_bytes(raw)
    meta={'request':params,'url':url,'run_initialization':str(run),'delivery_allowance_hours':DELIVERY_HOURS,
        'available_at_assumed':str(run+DELIVERY_HOURS*HOUR),'retrieved_at':datetime.now(timezone.utc).isoformat(),
        'model':model,'response_sha256':sha(raw_path),'returned_latitude':obj['latitude'],'returned_longitude':obj['longitude'],
        'units':obj['hourly_units'],'first_valid_time':str(pd.Timestamp(obj['hourly']['time'][0],unit='s',tz='UTC')),
        'last_valid_time':str(pd.Timestamp(obj['hourly']['time'][-1],unit='s',tz='UTC')),
        'availability_evidence':'Archived initialization with conservative 8-hour assumed delivery; historical publication was not directly observed.',
        'attribution':'Open-Meteo and NOAA GFS / ECMWF. https://open-meteo.com/en/docs/single-runs-api'}
    write_json(meta_path,meta)
    return meta

def fetch_origins(cache,origins,model='gfs_global'):
    report=[]
    for i,issue in enumerate(sorted(set(map(stamp,origins)))):
        if issue<stamp('2026-04-03'):continue
        try:
            meta=fetch_run(cache,issue,model)
            report.append({'issue_time':str(issue),'status':'ok','hash':meta['response_sha256']})
        except Exception as e:
            report.append({'issue_time':str(issue),'status':'failed','error':str(e)})
            print('Weather fetch failed:',issue,str(e)[:150],flush=True)
        if i%10==0:print(f'Weather cache {i+1}/{len(origins)}',flush=True)
        time.sleep(.2)
    write_json(Path(cache)/'acquisition_report.json',report)
    return report

class WeatherCache:
    def __init__(self,path,model='gfs_global'):
        self.path=Path(path);self.model=model;self.loaded={}

    def _read(self,issue):
        key=cache_key(issue,self.model)
        if key in self.loaded:return self.loaded[key]
        raw=self.path/(key+'.json');mp=self.path/(key+'.meta.json')
        if not mp.exists():return None
        meta=json.loads(mp.read_text())
        if meta['model']!=self.model or sha(raw)!=meta['response_sha256']:raise ValueError('Weather provenance mismatch')
        run=pd.Timestamp(meta['run_initialization'])
        if run+meta['delivery_allowance_hours']*HOUR>stamp(issue):raise ValueError('Weather run unavailable at issue')
        if run!=run_for_issue(issue):raise ValueError('Unexpected run cycle')
        obj=json.loads(raw.read_text());h=pd.DataFrame(obj['hourly'])
        h.index=pd.to_datetime(h.pop('time'),unit='s',utc=True)
        if obj['hourly_units']['wind_speed_10m']!='m/s':raise ValueError('Expected wind in m/s')
        if obj['hourly_units']['precipitation']!='mm':raise ValueError('Expected precipitation in mm')
        if not h.index.is_unique:raise ValueError('Duplicate weather valid times')
        self.loaded[key]=(h,meta)
        return h,meta

    def for_rows(self,rows):
        out=pd.DataFrame(np.nan,index=np.arange(len(rows)),columns=FEATURES)
        out['wx_missing']=1.
        rows=rows.reset_index(drop=True)
        for issue,indices in rows.groupby('issue_time').groups.items():
            payload=self._read(issue)
            if payload is None:continue
            h,meta=payload
            ends=pd.DatetimeIndex(rows.iloc[indices].hour_end).tz_convert('UTC')
            # IST-hour midpoint lies on the source's UTC hourly grid.
            mid=ends-pd.Timedelta(minutes=30)
            at=h.reindex(mid)
            speed=at.wind_speed_10m.to_numpy();direction=np.radians(at.wind_direction_10m.to_numpy())
            # Each source rain value covers its preceding UTC hour. Two half-hour overlaps.
            rain=.5*h.precipitation.reindex(ends.floor('h')).to_numpy()+.5*h.precipitation.reindex(ends.ceil('h')).to_numpy()
            vals=np.column_stack([at.temperature_2m,at.relative_humidity_2m,-speed*np.sin(direction),-speed*np.cos(direction),
                rain,at.boundary_layer_height,speed*at.boundary_layer_height,
                np.repeat((stamp(issue)-pd.Timestamp(meta['run_initialization']))/HOUR,len(indices)),np.zeros(len(indices))])
            out.iloc[indices]=vals
            out.loc[indices,'wx_missing']=(~np.isfinite(vals[:,:7]).all(axis=1)).astype(float)
        return out.astype('float32')

    def hashes(self):
        return {p.name:sha(p) for p in sorted(self.path.glob('*.json'))}

def required_origins(root,config):
    from .data import load
    from .validation import folds
    from .experiments import prediction_schedule
    d=load(root);h=d[config['dataset']]
    first=(max(h.groupby('location_id').hour_end.min())+pd.Timedelta(days=35)).normalize()
    last=h.hour_end.max().normalize()
    origins=list(pd.date_range(first,last,freq=f"{config['day_stride']}D"))
    origins += [f['issue_time'] for f in folds(root)]
    origins += list(prediction_schedule(d['test'],d['augmented'],config).issue_time.unique())
    return sorted(set(stamp(x) for x in origins if stamp(x)>=stamp('2026-04-03')))
