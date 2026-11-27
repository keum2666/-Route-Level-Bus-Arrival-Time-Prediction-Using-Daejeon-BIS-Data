"""SON29 후보: 그날 혼잡 지수. 꽉 찬 1시간 블록(앞뒤 시가 모두 있는 차량·시)의 3600 ÷ 예측 합을
같은 날·노선·방향·시(그리고 정류장 구간대)로 평균해 메타 입력에 추가. 한 대의 비율보다 덜 흔들리는 '오늘 이 시간 이 노선이 막혔나'.
정답은 안 씀(시 + 1단계 평균 예측만). 실행: python experiments/son29/son29_dayjam.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son22'), str(HERE.parent / 'son19')]
import son22_stack3  # noqa: E402
from son15_grid import folds  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack import run  # noqa: E402


def dayjam(rows, avg):
    d = rows.reset_index(drop=True)
    a = pd.Series(np.asarray(avg, dtype=float))
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    cnt = key.value_counts()
    full = ((vd + '|' + (d.arrive_hour - 1).astype(str)).map(cnt).fillna(0).gt(0)
            & (vd + '|' + (d.arrive_hour + 1).astype(str)).map(cnt).fillna(0).gt(0))
    ratio = (3600 / a.groupby(key).transform('sum').clip(lower=60)).where(full)
    lratio = np.log(ratio.clip(0.2, 5))
    r = pd.DataFrame(index=d.index)
    g0 = [d.route_id, d.direction, d.date, d.arrive_hour]
    seg = d.stop_seq // 10
    for name, grp in (('jam_rdh', g0), ('jam_rdhs', g0 + [seg]), ('jam_rd', [d.route_id, d.direction, d.date]),
                      ('jam_rh', [d.route_id, d.date, d.arrive_hour])):
        r[name] = lratio.groupby(grp).transform('mean')
        r[name + '_n'] = lratio.groupby(grp).transform('count')
    r['jam_self'] = lratio - r.jam_rdh
    return r


if __name__ == '__main__':
    vals = folds()
    cache = son22_stack3.cache_for(NAMES, vals)
    o, l, _ = run(cache, vals)
    print('SON22', o, flush=True)
    for k in cache:
        X, y = cache[k]
        cache[k] = (pd.concat([X, dayjam(vals[k][1], X.avg18.to_numpy())], axis=1), y)
    o, l, _ = run(cache, vals)
    print('+ 그날 혼잡', o, flush=True)
