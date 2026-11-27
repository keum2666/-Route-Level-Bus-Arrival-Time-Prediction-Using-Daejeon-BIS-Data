"""SON29 후보: 목·금 메타를 CatBoost(MAE)로도 학습해 LightGBM 메타(SON22 입력)와 섞기.
검증: 대회 월·화·수 하루씩 빼기 + 연습 목·금 (son22_stack.run과 같은 학습 날 규칙).
실행: python experiments/son29/son29_catmeta.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son22'), str(HERE.parent / 'son19')]
import son22_stack3  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST  # noqa: E402
from son18_block import NAMES  # noqa: E402


def cat_meta(X, y, seed=0, depth=6, iters=1500, lr=.05):
    return CatBoostRegressor(iterations=iters, depth=depth, learning_rate=lr, loss_function='MAE', thread_count=8,
                             random_seed=seed, verbose=False, allow_writing_files=False).fit(X, y - X.avg18)


if __name__ == '__main__':
    vals = folds()
    cache = son22_stack3.cache_for(NAMES, vals)
    (HERE / 'preds').mkdir(exist_ok=True)
    res = {}
    for T in vals:
        tr = [k for k in CONTEST if k != T] + (['prac'] if T != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = cache[T]
        pl = np.clip(Xv.avg18 + np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(3)], axis=0), 0, None).to_numpy()
        pc = np.clip(Xv.avg18 + cat_meta(Xt, yt).predict(Xv), 0, None).to_numpy()
        np.save(HERE / 'preds' / f'catmeta_{T}.npy', pc); np.save(HERE / 'preds' / f'lgbmeta_{T}.npy', pl)
        res[T] = {w: round(mae((1 - w) * pl + w * pc, yv), 3) for w in (0, .25, .5, .75, 1)}
        print(T, res[T], flush=True)
    for w in (0, .25, .5, .75, 1):
        print(f'CatBoost 비율 {w}: 대회', round(np.mean([res[k][w] for k in CONTEST]), 3), '| 연습', res['prac'][w])
