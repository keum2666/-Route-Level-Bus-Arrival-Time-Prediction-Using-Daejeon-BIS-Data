"""분 채우기 개선(minute5): 한 시간대로 끝난 운행의 시작 시각을 같은 차량 앞·뒤 운행에서 이어 올 때
'운행 사이 시간'을 학습일 정답으로 배운 노선·방향별 중앙값으로 더하고, 흩어짐(IQR)으로 가중 평균.

son18_gap.py: 방향 0 운행 앞 사이 시간 중앙값 43~62분, 방향 1 운행 앞은 0.5~12분. son16_minute3은 0으로 가정했음.
학습 행·평가 행 모두 learn(정답 있는 날)에서 배운 표를 씀. 표 계산에는 learn의 정답만 씀.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son16')]
from son14_features import add_trips  # noqa: E402
from son14_minute2 import expected_seconds, minute2_features  # noqa: E402
from son16_headway_oracle import true_clock  # noqa: E402

_GAP = {}


def trip_table(f, clk_col, e_col):
    d = add_trips(f)
    g = d.groupby('trip')
    t = g.agg(veh=('vehicle_id', 'first'), date=('date', 'first'), route=('route_id', 'first'),
              dirn=('direction', 'first'), h0=('arrive_hour', 'min'), h1=('arrive_hour', 'max'),
              start=(clk_col, 'first'), last=(clk_col, 'last'), last_e=(e_col, 'last'), dur=(e_col, 'sum'))
    t['end'] = t['last'] + t.last_e
    sp = t.veh.eq(t.veh.shift()) & t.date.eq(t.date.shift())
    t['gap'] = (t.start - t.end.shift()).where(sp)     # 이 운행 앞 사이 시간(초)
    return d, t, sp


def gap_table(learn):
    key = (len(learn), learn.row_id.iloc[0], learn.row_id.iloc[-1])
    if key not in _GAP:
        parts = []
        for day in learn.date.unique():
            f = learn[learn.date.eq(day)]
            f = f.assign(_c=true_clock(f, f.tt_sec).to_numpy(), _t=f.tt_sec.astype(float))
            parts.append(trip_table(f, '_c', '_t')[1])
        t = pd.concat(parts).dropna(subset=['gap'])
        q = t.groupby(['route', 'dirn']).gap.quantile([.25, .5, .75]).unstack()
        _GAP[key] = pd.DataFrame({'med': q[.5], 'sd': ((q[.75] - q[.25]) / 1.35).clip(lower=60)})
    return _GAP[key]


def minute5_features(learn, f):
    gt = gap_table(learn)
    m = minute2_features(learn, f)
    e = expected_seconds(learn, f).to_numpy()
    f2 = f.assign(_e=e, _c=(m.frac_hour2 * 3600).to_numpy())
    d, t, sp = trip_table(f2, '_c', '_e')
    sn = t.veh.eq(t.veh.shift(-1)) & t.date.eq(t.date.shift(-1))
    own = t.join(gt, on=['route', 'dirn'])
    nxt = t.shift(-1)[['route', 'dirn', 'start']].join(gt, on=['route', 'dirn'])
    c1 = (t.end.shift() + own.med).where(sp)                 # 앞 운행 끝 + 이 운행 앞 사이 시간
    c2 = (nxt.start - nxt.med - t.dur).where(sn)              # 뒤 운행 시작 − 뒤 운행 앞 사이 시간 − 이 운행 소요
    w1 = (1 / own.sd ** 2).where(c1.notna(), 0); w2 = (1 / nxt.sd ** 2).where(c2.notna(), 0)
    start = (c1.fillna(0) * w1 + c2.fillna(0) * w2) / (w1 + w2)
    single = t.h0.eq(t.h1)
    lo, hi = t.h0 * 3600, (t.h0 + 1) * 3600 - t.dur.clip(upper=3500)
    start = start.clip(lower=lo, upper=hi).where(single)
    cum = d.groupby('trip')._e.cumsum() - d._e
    fh5 = ((d.trip.map(start) + cum) / 3600).clip(upper=d.arrive_hour + .999)
    r = pd.DataFrame(index=d.index)
    r['frac_hour5'] = (d._c / 3600).fillna(fh5)
    r['frac_mid5'] = r.frac_hour5 + d._e / 7200
    return r.reindex(f.index)


if __name__ == '__main__':
    # 정확도 확인: 시 경계가 있는 운행을 '없다고 치고' 이어 온 추정만으로 시작 시각을 맞혀 봄(대회 수요일)
    from common import load_contest
    tr, _ = load_contest()
    L, V = tr[tr.date.ne('2024-09-25')], tr[tr.date.eq('2024-09-25')]
    gt = gap_table(L); print(gt.round(0))
    tc = true_clock(V, V.tt_sec)
    f2 = V.assign(_c=tc.to_numpy(), _t=V.tt_sec.astype(float))
    d, t, sp = trip_table(f2, '_c', '_t')
    sn = t.veh.eq(t.veh.shift(-1))
    own = t.join(gt, on=['route', 'dirn']); nxt = t.shift(-1)[['route', 'dirn', 'start']].join(gt, on=['route', 'dirn'])
    for nm, c in [('gap=0 앞', t.end.shift().where(sp)), ('gap=0 뒤', (nxt.start - t.dur).where(sn)),
                  ('학습 gap 앞', (t.end.shift() + own.med).where(sp)), ('학습 gap 뒤', (nxt.start - nxt.med - t.dur).where(sn))]:
        err = (c - t.start).abs() / 60
        print(f'{nm:10s} 시작 시각 오차(분) 중앙값 {err.median():.1f} 평균 {err.mean():.1f}')
