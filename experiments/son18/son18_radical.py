"""SON18 이후 후보: 틀을 바꾸는 시도. 기준은 SON15 단일(gbm, frac_mid2) 대회 평일 23.137 / 연습 목·금 26.061.

- ratio : 정답을 '구간·시 중앙값 대비 배율'로 바꿔 학습(가중치 = 중앙값이라 손실은 그대로 MAE).
          트리가 '몇 초'가 아니라 '평소보다 몇 % 느린가'로 나눠, 구간끼리 패턴을 공유함.
- resid : 정답 − 구간·시 중앙값을 학습.
- onehot: 노선·방향·시·첨두 구분을 원핫으로 풀어 넣음(구간은 범주 그대로).
- linear: LightGBM linear_tree(잎마다 직선) — 분에 따라 매끄럽게 바뀌게.
실행: python experiments/son18/son18_radical.py [config ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / "son16"), str(HERE)]
from common import as_category, base_features, make_lgbm, make_xgb  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402
from son16_grid import folds, score  # noqa: E402

OUT = HERE / 'preds'
SEG = ['route_id', 'direction', 'from_stop', 'to_stop']


def base_time(learn, f):
    """구간·시 중앙값, 없으면 구간 중앙값, 없으면 노선 중앙값."""
    a = learn.groupby(SEG + ['arrive_hour']).tt_sec.median().rename('a')
    b = learn.groupby(SEG).tt_sec.median().rename('b')
    c = learn.groupby('route_id').tt_sec.median().rename('c')
    r = f[SEG + ['arrive_hour']].join(a, on=SEG + ['arrive_hour']).join(b, on=SEG).join(c, on='route_id')
    return r.a.fillna(r.b).fillna(r.c).fillna(learn.tt_sec.median()).clip(lower=5).to_numpy()


def x_of(learn, f, onehot=False):
    r = base_features(f).join(minute2_features(learn, f)[['frac_mid2']])
    if onehot:
        oh = pd.get_dummies(pd.DataFrame({
            'r': f.route_id.astype(str), 'rd': f.route_id.astype(str) + '_' + f.direction.astype(str),
            'h': f.arrive_hour.astype(str), 'pp': r.peak_period.astype(str)}), dtype=float)
        r = r.join(oh)
    return r


def fit2(a, b, y, w=None, lgb_kw=None):
    lgb_kw = {'min_child_samples': 5, **(lgb_kw or {})}
    return np.mean([make_lgbm(**lgb_kw).fit(a, y, sample_weight=w).predict(b),
                    make_xgb(max_depth=8).fit(a, y, sample_weight=w).predict(b)], axis=0)


def run(name, learn, rows):
    if name == 'onehot':
        xl, xr = x_of(learn, learn, True), x_of(learn, rows, True)
        xr = xr.reindex(columns=xl.columns, fill_value=0.0)
        a, b = as_category(xl, xr)
        return fit2(a, b, learn.tt_sec)
    a, b = as_category(x_of(learn, learn), x_of(learn, rows))
    if name == 'linear':
        return np.mean([make_lgbm(min_child_samples=5, linear_tree=True, linear_lambda=1.0)
                        .fit(a, learn.tt_sec).predict(b),
                        make_xgb(max_depth=8).fit(a, learn.tt_sec).predict(b)], axis=0)
    bl, br = base_time(learn, learn), base_time(learn, rows)
    if name == 'ratio':
        return fit2(a, b, learn.tt_sec.to_numpy() / bl, w=bl) * br
    if name == 'resid':
        return fit2(a, b, learn.tt_sec.to_numpy() - bl) + br
    raise KeyError(name)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or ['ratio', 'resid', 'onehot', 'linear']:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = run(name, l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)
