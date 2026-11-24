"""숨은 변수 확인: 정답 통행시간으로 '실제 도착 시각'을 계산해 앞차·뒤차와의 실제 간격이 오차를 설명하는지 봄.

실제 도착 시각: 운행에서 처음 시가 바뀐 행의 출발 정류장 도착을 그 시 정각으로 두고 정답 통행시간을 앞뒤로 누적.
(정각과 실제의 차이는 경계 구간 하나 이내.) 시가 한 번도 안 바뀐 운행은 결측.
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


def headways(f, clock):
    d = f.assign(_c=clock).sort_values('_c')
    g = d.groupby(['date', 'route_id', 'direction', 'from_stop'])._c
    r = pd.DataFrame(index=d.index)
    r['hw_prev'] = (d._c - g.shift()) / 60
    r['hw_next'] = (g.shift(-1) - d._c) / 60
    return r.reindex(f.index)


if __name__ == '__main__':
    SP = sys.argv[1]
    o = pd.read_parquet(SP)
    o['res'] = o.tt_sec - o.pred
    o['clk'] = true_clock(o, o.tt_sec)
    h = headways(o, o.clk)
    o = o.join(h)
    o['ratio'] = o.hw_prev / o.interval_wd
    print('시각 계산된 행', o.clk.notna().mean().round(3))
    base = o.res.abs().mean()
    for c in ['hw_prev', 'hw_next', 'ratio']:
        x = o[c]
        q = pd.qcut(x.rank(method='first'), 10, labels=False).where(x.notna(), -1)
        med = o.groupby(q).res.transform('median')
        print(f'{c:8s} gain {base - (o.res - med).abs().mean():.3f} bins',
              o.groupby(q).res.median().round(1).tolist(), ' 구간', o.groupby(q)[c].median().round(1).tolist())
