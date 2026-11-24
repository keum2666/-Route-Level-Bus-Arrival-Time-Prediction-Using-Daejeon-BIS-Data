"""운행 사이 시간(같은 차량: 앞 운행 마지막 구간 도착 → 다음 운행 첫 정류장 도착)을 정답으로 재 봄(대회 학습 4일).
분 채우기(son16_minute3)가 '앞 운행 끝 = 이 운행 시작'으로 가정한 부분이 얼마나 틀리는지 확인.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son16')]
from common import load_contest  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son16_headway_oracle import true_clock  # noqa: E402

tr, _ = load_contest()
out = []
for day in sorted(tr.date.unique()):
    f = tr[tr.date.eq(day)]
    d = add_trips(f).assign(clk=true_clock(f, f.tt_sec))
    g = d.groupby('trip')
    t = g.agg(veh=('vehicle_id', 'first'), route=('route_nm', 'first'), dirn=('direction', 'first'),
              start=('clk', 'first'), last_clk=('clk', 'last'), last_tt=('tt_sec', 'last'),
              last_to=('to_stop', 'last'), first_from=('from_stop', 'first'))
    t['end'] = t.last_clk + t.last_tt
    sp = t.veh.eq(t.veh.shift())
    t['gap'] = (t.start - t.end.shift()).where(sp)
    t['same_stop'] = t.first_from.eq(t.last_to.shift())
    out.append(t.dropna(subset=['gap']).assign(day=day))
t = pd.concat(out)
print('운행 사이 시간(초) 분위', t.gap.quantile([.05, .25, .5, .75, .95]).round(0).to_dict(), 'n', len(t))
print('이어지는 정류장이 같은 비율', t.same_stop.mean().round(3))
print(t.groupby(['route', 'dirn']).gap.describe(percentiles=[.25, .5, .75]).round(0))
