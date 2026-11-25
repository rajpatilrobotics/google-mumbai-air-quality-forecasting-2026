import numpy as np
import pandas as pd
import pytest
from mumbai.common import STATIONS,HOUR,stamp
from mumbai.data import aggregate_quarters
from mumbai.features import FeatureBuilder
from mumbai.validation import history_at,score_table


def test_midnight_right_closed_and_unique_quarters():
    t=pd.date_range(stamp('2026-01-01 23:15'),periods=4,freq='15min')
    q=pd.DataFrame({'from':t,'to':t+pd.Timedelta(minutes=15),'value':[1.,2.,3.,4.]})
    a=aggregate_quarters(q,11611,'cpcb_15m','fixture','fixture')
    assert len(a)==1 and a.iloc[0].hour_end==stamp('2026-01-02')
    assert a.iloc[0].pm25==2.5 and a.iloc[0].available_end==stamp('2026-01-02 00:15')
    assert len(history_at(a,stamp('2026-01-02'),stamp('2026-01-02')))==0
    assert len(history_at(a,stamp('2026-01-02 00:15'),stamp('2026-01-02')))==1
    with pytest.raises(ValueError): aggregate_quarters(pd.concat([q,q.iloc[[0]]]),11611,'cpcb_15m','duplicate','fixture')

def test_future_perturbation_invariance_and_irregular_grid():
    t=pd.date_range(stamp('2026-01-01'),periods=24*60,freq='h')
    rows=[]
    for sid in STATIONS:
        rows.append(pd.DataFrame({'location_id':sid,'hour_end':t,'available_end':t,'pm25':np.arange(len(t))%50+1}))
    h=pd.concat(rows,ignore_index=True)
    issue=stamp('2026-02-15');cutoff=issue-72*HOUR
    h=h[~h.hour_end.eq(cutoff-HOUR)].copy()
    query=pd.DataFrame({'location_id':list(STATIONS),'hour_end':[issue+HOUR]*4})
    a=FeatureBuilder(h).at(query,issue,cutoff)
    changed=h.copy();changed.loc[changed.hour_end>cutoff,'pm25']=987654321
    b=FeatureBuilder(changed).at(query,issue,cutoff)
    pd.testing.assert_frame_equal(a,b)
    assert a.lag_1.isna().all()
    assert a.coverage_24.eq(23/24).all()
    assert a.horizon_hours.eq(73).all()
    assert not any(x in a for x in ['target','pm25','mean','count','scoring_block','available_at'])


def test_scores_pool_squared_error():
    x=pd.DataFrame({'regime':['recent']*3,'gap_days':[3]*3,'fold_id':['a','a','b'],'location_id':[11611]*3,'target':[0,0,0],'prediction':[1,1,4]})
    scores=score_table(x)
    assert scores[scores.scope.eq('regime/gap_days')].iloc[0].rmse==np.sqrt(6)

def test_weather_availability_and_accumulation(tmp_path):
    import json
    from mumbai.common import sha,write_json
    from mumbai.weather import WeatherCache,run_for_issue,cache_key
    issue=stamp('2026-09-02');run=run_for_issue(issue)
    assert run+8*HOUR<=issue
    t=pd.date_range(run,periods=96,freq='h')
    h={'time':(t.as_unit('s').asi8).tolist(),'temperature_2m':[20.]*96,'relative_humidity_2m':[60.]*96,
        'wind_speed_10m':[2.]*96,'wind_direction_10m':[90.]*96,'precipitation':list(range(96)),'boundary_layer_height':[100.]*96}
    raw=tmp_path/(cache_key(issue)+'.json');write_json(raw,{'hourly':h,'hourly_units':{'wind_speed_10m':'m/s','precipitation':'mm'}})
    mp=raw.with_suffix('.meta.json');write_json(mp,{'model':'gfs_global','response_sha256':sha(raw),'run_initialization':str(run),'delivery_allowance_hours':8})
    q=pd.DataFrame({'issue_time':[issue],'hour_end':[issue+HOUR]})
    x=WeatherCache(tmp_path).for_rows(q).iloc[0]
    assert abs(x.wx_wind_u+2)<1e-5 and abs(x.wx_wind_v)<1e-5
    assert x.wx_ventilation==200 and x.wx_missing==0
    end=(issue+HOUR).tz_convert('UTC');expected=((end.floor('h')-run)/HOUR+(end.ceil('h')-run)/HOUR)/2
    assert x.wx_rain==expected
    meta=json.loads(mp.read_text());meta['delivery_allowance_hours']=100;write_json(mp,meta)
    with pytest.raises(ValueError,match='unavailable'):WeatherCache(tmp_path).for_rows(q)

def test_chronos_gap_slicing_and_future_invariance():
    from mumbai.pretrained import ChronosForecaster,context_frames
    t=pd.date_range(stamp('2026-01-01'),periods=24*60,freq='h')
    h=pd.concat([pd.DataFrame({'location_id':sid,'hour_end':t,'available_end':t,'pm25':np.arange(len(t))%50}) for sid in STATIONS])
    issue=stamp('2026-02-15');cutoff=issue-72*HOUR
    q=pd.DataFrame({'location_id':list(sorted(STATIONS))*2,'hour_end':[issue+HOUR]*4+[issue+48*HOUR]*4})
    class StubPipeline:
        def predict_df(self,past,**kw):
            assert kw['prediction_length']==120
            assert past.timestamp.max()==cutoff.tz_localize(None)
            frames=[]
            for sid in sorted(STATIONS):
                frames.append(pd.DataFrame({'item_id':str(sid),'timestamp':pd.date_range(cutoff.tz_localize(None)+HOUR,periods=120,freq='h'),'predictions':np.arange(1,121)}))
            return pd.concat(frames)
    model=ChronosForecaster({'context_length':168,'max_horizon':168},StubPipeline())
    a=model.predict(h,q,issue,cutoff)
    assert np.array_equal(a,[73]*4+[120]*4)
    h.loc[h.hour_end>cutoff,'pm25']=999999
    assert np.array_equal(a,model.predict(h,q,issue,cutoff))
