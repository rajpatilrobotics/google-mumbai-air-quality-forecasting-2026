"""Immutable input audit and source-specific normalization. No source guessing."""
from pathlib import Path
import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from .common import TZ, KEY, STATIONS, HOUR, times, stamp, sha, digest, write_json

OPEN_FILES = {
    'a4093a01-ce53-4740-8138-706b0cfdd8e3.csv': 11606,
    '2123fa6b-3260-4428-9fd0-669848bfb787.csv': 3409510,
    'e00bab2c-8c23-42d9-9ea5-306bab5cf1ae.csv': 11611,
    '7001f676-43d3-4c7b-b5ff-e7dee0e95f83.csv': 3409511,
}

def verify_research(root):
    from .transport import verify_transport
    return verify_transport(root)['manifest_entries']

def read_official(path):
    train = pd.read_csv(path/'Train.csv')
    test = pd.read_csv(path/'Test.csv', dtype={'ID': str})
    sample = pd.read_csv(path/'SampleSubmission.csv', dtype={'ID': str})
    stations = pd.read_csv(path/'Stations.csv')
    if set(stations.location_id) != set(STATIONS): raise ValueError('Unexpected station set')
    for sid, (name, sensor, _) in STATIONS.items():
        station = stations[stations.location_id == sid].iloc[0]
        assert station.station_name == name and station.selected_sensor == sensor
        for frame in [train, test]:
            assert frame.loc[frame.location_id == sid, 'sensor_id'].eq(sensor).all()
        assert train.loc[train.location_id == sid, 'station_name'].eq(name).all()
    assert set(train.location_id) == set(test.location_id) == set(STATIONS)
    assert np.isfinite(train.pm25).all() and train.pm25.ge(0).all()
    assert np.array_equal(train['mean'], train.pm25)
    assert train['count'].isin([3, 4]).all()
    train['hour_end'] = times(train.timestamp_ist)
    train['available_end'] = train.hour_end
    train['source'] = 'zindi'
    train['source_id'] = train.series_id
    train['normalization'] = 'official_hour_end'
    train['source_file'] = 'Train.csv'
    train['retrieved_at'] = str(stamp('2026-10-27')) if path.name=='zindi_2026-10-27' else 'user_supplied_release; see input hashes'
    train['interval_start'] = train.hour_end-HOUR
    test['hour_end'] = times(test.target_end_ist)
    test['interval_start'] = times(test.target_start_ist)
    assert (test.hour_end-test.interval_start).eq(HOUR).all()
    assert not train.duplicated(KEY).any() and not test.duplicated(KEY).any()
    assert test.ID.is_unique and len(test) == 2592 and test.ID.equals(sample.ID)
    # Later official releases may legitimately contain earlier public keys.
    assert train.hour_end.dt.minute.eq(0).all() and test.hour_end.dt.minute.eq(0).all()
    return train, test, sample, stations

def aggregate_quarters(frame, sid, source, filename, retrieved):
    frame = frame.copy()
    if frame['from'].duplicated().any(): raise ValueError(f'Duplicate quarter timestamps: {filename}')
    assert frame['from'].dt.minute.isin([0, 15, 30, 45]).all()
    frame = frame[np.isfinite(frame.value) & frame.value.ge(0)]
    frame['hour_end'] = frame['from'].dt.ceil('h')
    h = frame.groupby('hour_end').agg(pm25=('value', 'mean'), count=('value', 'size'),
        available_end=('to', 'max'), original_first_from=('from', 'min'), original_last_to=('to', 'max')).reset_index()
    h = h[h['count'].ge(3)].copy()
    assert h['count'].le(4).all()
    h['location_id'] = sid
    h['station_name'] = STATIONS[sid][0]
    h['source'] = source
    h['source_id'] = STATIONS[sid][2]
    h['source_file'] = filename
    h['retrieved_at'] = retrieved
    h['normalization'] = 'right_closed_Date_From' if source == 'cpcb_15m' else 'wall_clock_IST_right_closed'
    h['interval_start'] = h.hour_end-HOUR
    return h

def read_opencity(path, sid):
    df = pd.read_csv(path, low_memory=False)
    # This correction is authorized only for the four hashed research snapshots.
    wall = pd.to_datetime(df.Timestamp.str.slice(0, 19), errors='coerce')
    valid = wall.notna()
    assert df.loc[valid, 'Station ID'].eq(STATIONS[sid][2]).all()
    assert df.loc[valid, 'Station Name'].eq(STATIONS[sid][0]).all()
    t = wall[valid].dt.tz_localize(TZ)
    f = pd.DataFrame({'from': t, 'to': t, 'value': pd.to_numeric(df.loc[valid, 'PM2.5 (µg/m³)'], errors='coerce')})
    return aggregate_quarters(f, sid, 'opencity_15m', path.name, str(stamp('2026-10-27')))

def xlsx_rows(path):
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        strings = [''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
        rows = {}
        for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//m:sheetData/m:row', ns):
            cells = {}
            for c in row:
                col = ''.join(x for x in c.get('r') if x.isalpha())
                val = c.find('m:v', ns)
                val = val.text if val is not None else ''
                if c.get('t') == 's' and val: val = strings[int(val)]
                if c.get('t') == 'inlineStr': val = ''.join(c.find('m:is', ns).itertext())
                cells[col] = val
            rows[int(row.get('r'))] = cells
    return rows

def read_cpcb(path):
    rows = xlsx_rows(path)
    name = rows[6]['C']
    matches = [sid for sid, station in STATIONS.items() if station[0] == name]
    if len(matches) != 1: raise ValueError(f'Unrecognized CPCB station/operator: {name}')
    if rows[8]['C'] != '15M': raise ValueError('Only 15M exports are admitted as target labels')
    df = pd.DataFrame([r for n, r in rows.items() if n > 11])
    f = pd.DataFrame({'from': pd.to_datetime(df.A, format='%d-%m-%Y %H:%M').dt.tz_localize(TZ),
        'to': pd.to_datetime(df.B, format='%d-%m-%Y %H:%M').dt.tz_localize(TZ),
        'value': pd.to_numeric(df.C, errors='coerce')})
    assert (f['to']-f['from']).eq(pd.Timedelta(minutes=15)).all()
    retrieved = rows[3].get('A', '') + ' ' + rows[3].get('F', '')
    return aggregate_quarters(f, matches[0], 'cpcb_15m', path.name, retrieved)

def admit_live(frame,test,canonical):
    frame=frame.copy()
    # Export time is concrete evidence for a newly supplied live observation snapshot.
    export=frame.retrieved_at.str.replace('Date: ', '',regex=False).str.replace('Time: ', '',regex=False)
    export=pd.to_datetime(export,format='%d-%m-%Y %H:%M:%S').dt.tz_localize(TZ)
    frame['source_export_time']=export
    frame['available_end']=pd.concat([frame.available_end,export],axis=1).max(axis=1)
    frame['source']='cpcb_live_15m'
    protected=test[test.scoring_block.isin(['public','private'])][KEY]
    protected=protected.merge(canonical[KEY],on=KEY,how='left',indicator=True)
    protected=protected.loc[protected._merge.eq('left_only'),KEY]
    joined=frame.merge(protected.assign(protected=True),on=KEY,how='left',validate='one_to_one')
    dropped=int(joined.protected.eq(True).sum())
    return joined.loc[~joined.protected.eq(True)].drop(columns='protected'),dropped


def prepare(root, official_dir=None, fresh_cpcb_dir=None):
    root = Path(root)
    research = root/'data/raw/mumbai_research'
    verified = verify_research(research)
    official = Path(official_dir) if official_dir else research/'work/data/zindi_2026-10-27'
    train, test, sample, stations = read_official(official)
    open_frames = [read_opencity(research/'work/data/opencity'/name, sid) for name, sid in OPEN_FILES.items()]
    cpcb_frames = [read_cpcb(p) for p in sorted((research/'work/data/cpcb/history_2026').glob('*.xlsx'))]
    oc, cpcb = pd.concat(open_frames, ignore_index=True), pd.concat(cpcb_frames, ignore_index=True)
    # These raw pre-evaluation exports must never contain active public answers.
    assert cpcb.hour_end.le(stamp('2026-10-22')).all()
    assert oc.hour_end.le(stamp('2026-01-01')).all()
    live_files=sorted(Path(fresh_cpcb_dir).glob('*.xlsx')) if fresh_cpcb_dir else []
    live_frames=[];protected_live_rows=0
    for p in live_files:
        admitted,dropped=admit_live(read_cpcb(p),test,train)
        live_frames.append(admitted);protected_live_rows+=dropped
    live=pd.concat(live_frames,ignore_index=True) if live_frames else pd.DataFrame()
    if len(live) and live.duplicated(KEY).any():raise ValueError('Overlapping fresh CPCB snapshots: supply one explicit version per station/hour')
    # Frozen audited history has precedence over new exports at overlapping historical keys.
    all_sources = pd.concat([train, cpcb, oc, live], ignore_index=True)
    conflict = all_sources.merge(train[KEY+['pm25']], on=KEY, suffixes=('', '_canonical'))
    conflict = conflict[conflict.source.ne('zindi')].copy()
    conflict['difference'] = conflict.pm25-conflict.pm25_canonical
    augmented = all_sources.drop_duplicates(KEY, keep='first').sort_values(KEY).reset_index(drop=True)
    assert not augmented.duplicated(KEY).any()
    sample_checks = []
    for p in sorted((research/'work/data/cpcb/samples').glob('*.xlsx')):
        m = read_cpcb(p).merge(train[KEY+['pm25']], on=KEY, suffixes=('_external', '_canonical'))
        error = (m.pm25_external-m.pm25_canonical).abs().max()
        assert error < 1e-8
        sample_checks.append({'file': p.name, 'n': len(m), 'max_error': error})
    # Confirm on a late overlap block without fitting any timestamp correction.
    alignment = conflict[conflict.hour_end.ge(stamp('2025-10-01')) & conflict.pm25.le(1000) & conflict.pm25_canonical.le(1000)].groupby(['source','location_id']).difference.agg(['count', lambda s: s.abs().mean()]).reset_index()
    alignment.columns = ['source','location_id','n','mae']
    out = root/'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in [('canonical',train), ('augmented',augmented), ('test',test), ('stations',stations), ('all_sources',all_sources)]:
        frame.to_parquet(out/f'{name}.parquet', index=False)
    sample.to_csv(out/'sample.csv', index=False)
    conflict.to_csv(out/'source_conflicts.csv', index=False)
    alignment.to_csv(out/'alignment_confirmation.csv', index=False)
    from .transport import logical_input_hashes,verify_transport
    inputs = logical_input_hashes(research)
    transport_evidence=verify_transport(research)
    for p in sorted(official.glob('*.csv')): inputs['official/'+p.name] = sha(p)
    for p in live_files:inputs['fresh_cpcb/'+p.name]=sha(p)
    report = {'research_files_verified': verified, 'transport_verification':transport_evidence, 'canonical_rows':len(train), 'fresh_cpcb_rows':len(live), 'protected_live_rows_excluded':protected_live_rows, 'opencity_rows':len(oc),
        'cpcb_rows':len(cpcb), 'augmented_rows':len(augmented), 'added_keys':len(augmented)-len(train),
        'canonical_extremes_over_1000':int(train.pm25.gt(1000).sum()), 'sample_alignment':sample_checks,
        'official_dir': str(official), 'inputs':inputs, 'data_hash':digest(inputs),
        'availability_policy':'Retrospective simulation: end <= cutoff, contributing end <= issue; historical first-publication unknown. Current downloads do not prove past availability.',
        'precedence':['zindi','cpcb_15m','opencity_15m','cpcb_live_15m'],
        'excluded':['CPCB 1H (different definition)','legacy/XKDR/auxiliary (unresolved mapping)','CAMS without initialization provenance']}
    write_json(out/'data_manifest.json',report)
    write_json(root/'reports/data_audit.json',report)
    print({k:report[k] for k in ['canonical_rows','opencity_rows','cpcb_rows','augmented_rows','added_keys']}, flush=True)
    return report

def load(root):
    p = Path(root)/'data/processed'
    return {name:pd.read_parquet(p/f'{name}.parquet') for name in ['canonical','augmented','test','stations']}
