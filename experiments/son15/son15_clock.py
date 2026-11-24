"""정답 통행시간으로 '실제 도착 시각'(초) 계산. 운행에서 처음 시가 바뀐 행의 출발 정류장 도착을 그 시 정각으로 두고
정답 통행시간을 앞뒤로 누적. 시가 한 번도 안 바뀐 운행은 결측. 분 채우기(son15_minute5)의 운행 사이 시간 학습에 씀.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from son14_features import add_trips  # noqa: E402


def true_clock(f, tt):
    d = add_trips(f.assign(_t=np.asarray(tt, float)))
    cum = d.groupby('trip')._t.cumsum() - d._t            # 운행 첫 행 도착부터 이 행 도착까지
    up = d.arrive_hour > d.groupby('trip').arrive_hour.shift()
    anchor_cum = cum.where(up).groupby(d.trip).transform('first')
    anchor_h = d.arrive_hour.where(up).groupby(d.trip).transform('first')
    return (anchor_h * 3600 + (cum - anchor_cum)).reindex(f.index)
