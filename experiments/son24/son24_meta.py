"""SON24 목·금 후보: SON22 메타(51개 + 블록 + 차량 순서 + 시 블록 위치)의 설정 다시 맞추기 + 이웃 예측 피처.
실행: python experiments/son24/son24_meta.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son19'), str(HERE.parent / 'son22'), str(HERE)]
import son19_stack  # noqa: E402,F401
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack3 import cache_for  # noqa: E402


def neighbors(rows, avg):
    d = rows.reset_index(drop=True)
    a = pd.Series(np.asarray(avg, dtype=float))
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    lay = d.from_name.eq(d.to_name)
    same_p = vd.eq(vd.shift())
    trip = (lay.shift().fillna(False).astype(bool) | ~same_p).cumsum()
    g = a.groupby(trip)
    r = pd.DataFrame(index=d.index)
    for k in (1, 2):
        r[f'nb_p{k}'] = a.shift(k).where(vd.eq(vd.shift(k)))
        r[f'nb_n{k}'] = a.shift(-k).where(vd.eq(vd.shift(-k)))
    r['trip_sum'] = g.transform('sum')
    r['trip_cum'] = g.cumsum() - a
    r['trip_frac'] = r.trip_cum / r.trip_sum.clip(lower=1)
    r['trip_hours'] = d.arrive_hour.groupby(trip).transform('max') - d.arrive_hour.groupby(trip).transform('min')
    r['trip_ratio'] = (r.trip_hours * 3600) / r.trip_sum.clip(lower=60)
    return r


def run(cache, seeds=3, **kw):
    out = {}
    for test in cache:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = cache[test]
        add = np.mean([fit_meta(Xt, yt, s, **kw).predict(Xv) for s in range(seeds)], axis=0)
        out[test] = round(mae(np.clip(Xv.avg18 + add, 0, None), yv), 3)
    out['contest'] = round(float(np.mean([out[k] for k in CONTEST])), 3)
    return out


if __name__ == '__main__':
    vals = folds()
    cache = cache_for(NAMES, vals)
    print('SON22 재현', run(cache), flush=True)
    for kw in [dict(colsample_bytree=0.5), dict(num_leaves=63), dict(n_estimators=1000, learning_rate=0.02),
               dict(min_child_samples=50), dict(colsample_bytree=0.5, n_estimators=900)]:
        print(kw, run(cache, **kw), flush=True)
    c2 = {k: (pd.concat([X, neighbors(vals[k][1], X.avg18.to_numpy())], axis=1), y) for k, (X, y) in cache.items()}
    print('+ 이웃·운행 예측', run(c2), flush=True)
    print('+ 이웃·운행 예측, colsample 0.5', run(c2, colsample_bytree=0.5), flush=True)
