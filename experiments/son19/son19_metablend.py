"""SON19 메타 모델 종류 섞기. 같은 메타 입력(SON18: 51개 편차 + 시 경계 블록)으로 LightGBM(기준, 시드 3)·XGBoost·CatBoost
메타를 각각 학습해 'y − avg18' 예측을 평균. 모두 MAE(L1) 손실.
실행: python experiments/son19/son19_metablend.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from son19_stack import CONTEST, NAMES18, build, fit_meta, folds, mae  # noqa: E402
from common import N_JOBS, make_xgb  # noqa: E402


def lgb(Xt, yt, Xv):
    return np.mean([fit_meta(Xt, yt, s, colsample_bytree=.5).predict(Xv) for s in range(3)], axis=0)


def xgb(Xt, yt, Xv):
    m = make_xgb(n_estimators=600, max_depth=6, learning_rate=.03, min_child_weight=50, colsample_bytree=.5)
    return m.fit(Xt, yt - Xt.avg18).predict(Xv)


def cat(Xt, yt, Xv):
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(loss_function='MAE', iterations=1500, depth=6, learning_rate=.05, random_seed=0,
                          thread_count=N_JOBS, verbose=False, allow_writing_files=False)
    return m.fit(Xt, yt - Xt.avg18).predict(Xv)


if __name__ == '__main__':
    vals = folds()
    cache = build(NAMES18, vals)
    adds = {}
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, _ = cache[test]
        adds[test] = {n: f(Xt, yt, Xv) for n, f in (('lgb', lgb), ('xgb', xgb), ('cat', cat))}
        print(test, 'done', flush=True)

    def show(name, w):
        out = {}
        for k in vals:
            a = sum(w[n] * adds[k][n] for n in w) / sum(w.values())
            out[k] = mae(np.clip(cache[k][0].avg18 + a, 0, None), cache[k][1])
        out['contest'] = float(np.mean([out[k] for k in CONTEST]))
        print(name, {k: round(v, 3) for k, v in out.items()}, flush=True)
    for name, w in (('lgb', {'lgb': 1}), ('xgb', {'xgb': 1}), ('cat', {'cat': 1}), ('lgb+xgb', {'lgb': 1, 'xgb': 1}),
                    ('lgb+cat', {'lgb': 1, 'cat': 1}), ('셋 평균', {'lgb': 1, 'xgb': 1, 'cat': 1}),
                    ('lgb 2 : xgb 1 : cat 1', {'lgb': 2, 'xgb': 1, 'cat': 1})):
        show(name, w)
