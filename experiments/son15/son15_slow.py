"""'이 버스가 평소보다 몇 % 느린가' 피처(정답 없이). 꽉 찬 1시간(시가 두 번 바뀐 사이)의 실제 합은 약 3600초.
학습일 구간·시간대 중앙값으로 그 사이 예상 합을 구해 3600 ÷ 예상 합을 계산하고, 같은 운행 전체로 평균해 퍼뜨림.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son14'))
import numpy as np
import pandas as pd
from son14_features import add_trips
from son14_minute2 import expected_seconds


def slow_features(learn, f, expected=None):
    e = expected_seconds(learn, f).to_numpy() if expected is None else expected
    d = add_trips(f.assign(_e=e))
    g = d.groupby('trip')
    fh, lh = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
    full = d.arrive_hour.ne(fh) & d.arrive_hour.ne(lh)
    th = d.groupby(['trip', 'arrive_hour'])
    n = th.stop_seq.transform('size'); span = th.stop_seq.transform('max') - th.stop_seq.transform('min') + 1
    exp_sum = th._e.transform('sum') * span / n          # 누락 정류장만큼 늘려 잡음
    r = pd.DataFrame(index=d.index)
    r['win_factor'] = (3600 / exp_sum).where(full)       # >1: 이 버스가 평소보다 느림
    r['trip_factor'] = r.win_factor.groupby(d.trip).transform('mean')
    return r.reindex(f.index)
