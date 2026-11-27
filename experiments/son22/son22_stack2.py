"""SON22 목·금: 차량 순서 피처 + 시 블록 안 위치·누적 예측 피처. 실행: python experiments/son22/son22_stack2.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son19'), str(HERE)]
import son19_stack  # noqa: E402
from son15_grid import folds  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack import run, seq  # noqa: E402

EXTRA = ['vb_pos', 'vb_left', 'vb_cum_before', 'vb_cum_after', 'vb_other', 'vb_full', 'vb_fill', 'nb_prev', 'nb_next',
         'trip_prev_n', 'trip_next_n']


def block2(rows, avg):
    d = rows.reset_index(drop=True)
    a = pd.Series(np.asarray(avg, dtype=float))
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    g = a.groupby(key)
    r = pd.DataFrame(index=d.index)
    r['vb_pos'] = g.cumcount()
    r['vb_left'] = g.transform('size') - r.vb_pos - 1
    r['vb_cum_before'] = g.cumsum() - a
    tot = g.transform('sum')
    r['vb_cum_after'] = tot - g.cumsum()
    r['vb_other'] = tot - a
    cnt = key.value_counts()
    prev_n = (vd + '|' + (d.arrive_hour - 1).astype(str)).map(cnt).fillna(0)
    next_n = (vd + '|' + (d.arrive_hour + 1).astype(str)).map(cnt).fillna(0)
    r['vb_full'] = ((prev_n > 0) & (next_n > 0)).astype(int)
    r['vb_fill'] = (3600 - r.vb_other).where(r.vb_full.eq(1))
    same_p, same_n = vd.eq(vd.shift()), vd.eq(vd.shift(-1))
    r['nb_prev'] = (a.shift() / a.clip(lower=5)).where(same_p)
    r['nb_next'] = (a.shift(-1) / a.clip(lower=5)).where(same_n)
    # 회차 앞·뒤 운행 길이(행 수): 운행 = 회차로 끊긴 구간
    lay = d.from_name.eq(d.to_name)
    trip = (lay.shift().fillna(False) | ~same_p).cumsum()
    tsize = trip.map(trip.value_counts())
    r['trip_prev_n'] = tsize.shift().where(same_p).to_numpy()
    r['trip_next_n'] = tsize.shift(-1).where(same_n).to_numpy()
    return r


if __name__ == '__main__':
    vals = folds()
    cache = son19_stack.build(NAMES, vals)
    for k in cache:
        X, y = cache[k]
        cache[k] = (pd.concat([X, seq(vals[k][1], X.avg18.to_numpy()), block2(vals[k][1], X.avg18.to_numpy())], axis=1), y)
    cols_all = list(cache['mon'][0].columns)
    o, l, P = run(cache, vals)
    print('+ 차량 순서 + 블록 위치', o, '회차', l, flush=True)
    np.save(HERE / 'preds' / 'stack_prac_seq2.npy', P['prac'])
