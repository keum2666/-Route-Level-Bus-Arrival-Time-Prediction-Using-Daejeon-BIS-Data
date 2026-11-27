"""SON22 목·금: SON18 메타 입력(51개 편차 + 시 경계 블록)에 차량 하루 순서 피처(son22_layover.seq_features 일부) 추가.
회차 행 MAE도 따로 출력. 실행: python experiments/son22/son22_stack.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son19'), str(HERE)]
import son19_stack  # noqa: E402  (경로·load 패치)
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_layover import seq_features  # noqa: E402

SEQ = ['vd_n', 'vd_dist', 'vd_lay_n', 'next_gap', 'prev_gap', 'prev2_gap', 'next2_gap', 'to_first', 'to_last',
       'vd_rows', 'vd_hours', 'prev_hour_n', 'next_hour_n']


def seq(rows, avg):
    d = rows.reset_index(drop=True).assign(lay=lambda t: t.from_name.eq(t.to_name))
    r = seq_features(d)[SEQ]
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    r['vd_ratio'] = 3600 / pd.Series(avg).groupby(key).transform('sum').clip(lower=60)
    r['is_lay'] = d.lay.astype(int)
    return r


def run(cache, vals, cols=None, seeds=3):
    out, lay_out = {}, {}
    preds = {}
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        sel = lambda X: X if cols is None else X[cols]
        Xt = pd.concat([sel(cache[k][0]) for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = sel(cache[test][0]), cache[test][1]
        add = np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(seeds)], axis=0)
        p = np.clip(Xv.avg18 + add, 0, None).to_numpy()
        preds[test] = p
        lay = vals[test][1].from_name.eq(vals[test][1].to_name).to_numpy()
        out[test] = round(mae(p, yv), 3); lay_out[test] = round(mae(p[lay], yv[lay]), 1)
    out['contest'] = round(float(np.mean([out[k] for k in CONTEST])), 3)
    return out, lay_out, preds


if __name__ == '__main__':
    vals = folds()
    cache = son19_stack.build(NAMES, vals)
    base_cols = list(cache['mon'][0].columns)
    for k in cache:
        X, y = cache[k]
        cache[k] = (pd.concat([X, seq(vals[k][1], X.avg18.to_numpy())], axis=1), y)
    o, l, P0 = run(cache, vals, base_cols)
    print('SON18', o, '회차', l, flush=True)
    o, l, P1 = run(cache, vals)
    print('+ 차량 순서', o, '회차', l, flush=True)
    (HERE / 'preds').mkdir(exist_ok=True); np.save(HERE / 'preds' / 'stack_prac_son18.npy', P0['prac']); np.save(HERE / 'preds' / 'stack_prac_seq.npy', P1['prac'])
