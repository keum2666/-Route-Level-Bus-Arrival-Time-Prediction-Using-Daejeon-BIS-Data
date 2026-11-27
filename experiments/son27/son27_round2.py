"""SON27 목·금: 메타 2회차. 1회차(SON22 메타) 예측으로 차량 순서·시 블록 피처를 다시 계산해 메타를 한 번 더 학습.
누수 방지: 검증 날 T의 2회차 학습 행 피처는 T를 뺀 날들로만 학습한 1회차 예측으로 만듦(중첩).
실행: python experiments/son27/son27_round2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son22'), str(HERE.parent / 'son19')]
import son22_stack3  # noqa: E402  (경로·load 패치)
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack import seq  # noqa: E402
from son22_stack2 import block2  # noqa: E402

SEEDS1 = 2
VARIANTS = {'all': None, 'no_dev': ['vd_ratio_r1', 'vb_cum_before_r1', 'vb_cum_after_r1', 'vb_other_r1', 'vb_fill_r1', 'nb_prev_r1', 'nb_next_r1'],
            'sums': ['vd_ratio_r1', 'vb_fill_r1']}
VAR = sys.argv[1] if len(sys.argv) > 1 else 'all'


def train_days(test):
    return [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])


def meta_pred(cache, tr, target, seeds):
    Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
    Xv = cache[target][0]
    add = np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(seeds)], axis=0)
    return np.clip(Xv.avg18 + add, 0, None).to_numpy()


def r2_features(rows, X, p1):
    s = seq(rows, p1)[['vd_ratio']].add_suffix('_r1')
    b = block2(rows, p1)[['vb_cum_before', 'vb_cum_after', 'vb_other', 'vb_fill', 'nb_prev', 'nb_next']].add_suffix('_r1')
    r = pd.concat([s, b], axis=1)
    r['r1_dev'] = p1 - X.avg18.to_numpy()
    return r if VARIANTS[VAR] is None else r[VARIANTS[VAR]]


if __name__ == '__main__':
    vals = folds()
    cache = son22_stack3.cache_for(NAMES, vals)
    res1, res2 = {}, {}
    for T in vals:
        tr = train_days(T)
        # 2회차 학습 행: 각 k의 1회차 예측은 T와 k를 뺀 날들로 학습
        parts, ys = [], []
        for k in tr:
            inner = [j for j in tr if j != k]
            p1 = meta_pred(cache, inner, k, SEEDS1)
            X = cache[k][0]
            parts.append(pd.concat([X, r2_features(vals[k][1], X, p1)], axis=1)); ys.append(cache[k][1])
        p1T = meta_pred(cache, tr, T, SEEDS1)
        XT = cache[T][0]
        XvT = pd.concat([XT, r2_features(vals[T][1], XT, p1T)], axis=1)
        Xt, yt = pd.concat(parts), np.concatenate(ys)
        add = np.mean([fit_meta(Xt, yt, s).predict(XvT) for s in range(3)], axis=0)
        p2 = np.clip(XvT.avg18 + add, 0, None).to_numpy()
        yv = cache[T][1]
        res1[T], res2[T] = round(mae(p1T, yv), 3), round(mae(p2, yv), 3)
        print(T, '1회차', res1[T], '2회차', res2[T], '반반', round(mae((p1T + p2) / 2, yv), 3), flush=True)
        (HERE / 'preds').mkdir(exist_ok=True); np.save(HERE / 'preds' / f'r2_{VAR}_{T}.npy', p2)
    for r in (res1, res2):
        r['contest'] = round(float(np.mean([r[k] for k in CONTEST])), 3)
    print('1회차', res1); print('2회차', res2)
