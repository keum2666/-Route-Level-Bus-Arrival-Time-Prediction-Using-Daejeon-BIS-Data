"""차량 하루 이력·기록 누락 피처(정답 없이 그날 입력만으로 계산)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son14'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from son14_features import add_trips
from son15_slow import slow_features


def gap_features(f):
    """운행 안에서 이 행 앞뒤로 기록이 빠진 정류장 수."""
    d = add_trips(f)
    g = d.groupby('trip').stop_seq
    r = pd.DataFrame(index=d.index)
    r['gap_before'] = (d.stop_seq - g.shift(1) - 1).fillna(0)
    r['gap_after'] = (g.shift(-1) - d.stop_seq - 1).fillna(0)
    r['trip_gaps'] = (r.gap_before > 0).groupby(d.trip).transform('sum')
    return r.reindex(f.index)


def vehicle_features(learn, f):
    """이 차량이 오늘 몇 번째 운행인지, 직전 운행의 느림 지수."""
    d = add_trips(f)
    s = slow_features(learn, f).reindex(d.index)
    t = d.assign(trip_factor=s.trip_factor).groupby('trip').agg(
        veh=('vehicle_id', 'first'), date=('date', 'first'), h0=('arrive_hour', 'min'), r0=('row_id', 'first'),
        tf=('trip_factor', 'first'))
    t = t.sort_values(['date', 'veh', 'h0', 'r0'])
    vg = t.groupby(['date', 'veh'])
    t['veh_trip_no'] = vg.cumcount()
    t['veh_prev_factor'] = vg.tf.shift(1)
    t['veh_day_factor'] = vg.tf.transform('mean')        # 이 차량의 오늘 전체 느림 지수
    r = d[['trip']].join(t[['veh_trip_no', 'veh_prev_factor', 'veh_day_factor']], on='trip').drop(columns='trip')
    return r.reindex(f.index)
