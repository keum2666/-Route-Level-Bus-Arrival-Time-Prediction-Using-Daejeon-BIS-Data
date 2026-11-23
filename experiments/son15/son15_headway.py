"""앞차·뒤차와의 간격(분) 피처(정답 없이). frac_hour2로 모든 버스의 정류장 도착 시각(분 단위)을 추정하고,
같은 날·같은 노선·같은 방향·같은 출발 정류장에서 시각순으로 정렬해 앞차(직전 버스)·뒤차와의 간격을 계산.
선행연구: 앞차와 간격이 길면 기다린 승객이 많아 정차가 길어짐(버스 몰림이면 짧아짐).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son14'))
import numpy as np
import pandas as pd
from son14_minute2 import minute2_features


def headway_features(learn, f, expected=None):
    t = minute2_features(learn, f, expected)['frac_hour2'] * 60          # 하루 중 분
    k = pd.DataFrame({'t': t, 'date': f.date, 'route_id': f.route_id, 'direction': f.direction,
                      'from_stop': f.from_stop}, index=f.index).dropna(subset=['t'])
    k = k.sort_values(['date', 'route_id', 'direction', 'from_stop', 't'])
    grp = k.groupby(['date', 'route_id', 'direction', 'from_stop']).t
    r = pd.DataFrame(index=k.index)
    r['headway_prev'] = grp.diff()
    r['headway_next'] = -grp.diff(-1)
    r = r.reindex(f.index)
    interval = np.select([pd.to_datetime(f.date).dt.day_of_week.eq(5), pd.to_datetime(f.date).dt.day_of_week.eq(6)],
                         [f.interval_sat, f.interval_sun], f.interval_wd).astype(float)
    r['headway_ratio'] = r.headway_prev / np.where(interval > 0, interval, np.nan)   # 배차간격 대비
    return r
