"""SON31 후보 2: SON27 목·금 검증 예측(2회차 반반) 위에서 회차 행 회차 모델 비율 다시 고르기(SON25는 SON22 기준 0.25).
실행: python experiments/son31/son31_laymix.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path[:0] = [str(E), str(E / 'son19'), str(E / 'son22'), str(E / 'son24')]
import son19_stack  # noqa: E402,F401
from son15_grid import folds  # noqa: E402
from son22_layover import frames, seq_features  # noqa: E402
from son24_laymix2 import FOLD, layover_preds  # noqa: E402

if __name__ == '__main__':
    vals = folds()
    allf = frames()
    X = seq_features(allf); X['y'] = allf.tt_sec
    for c in ('stop_med', 'stop_q25', 'stop_q75'):
        X[c] = np.nan
    A = E / 'son27' / 'preds'
    res = {}
    for k in vals:
        rows_ = vals[k][1]
        stack = (np.load(A / f'r2_{k}.npy') + np.load(A / f'r2_no_dev_{k}.npy')) / 2
        src, dates = FOLD.get(k, ('p', ['2024-09-26', '2024-09-27']))
        dates = [dates] if isinstance(dates, str) else dates
        lp = layover_preds(allf, X, src, dates)
        y = rows_.tt_sec.to_numpy(); m = rows_.from_name.eq(rows_.to_name).to_numpy()
        pl = np.full(len(rows_), np.nan)
        for dte, (h, p) in lp.items():
            pos = np.flatnonzero(m & rows_.date.eq(dte).to_numpy()); pl[pos] = p
        res[k] = {}
        for a in (0, .125, .25, .375, .5):
            mix = stack.copy(); mix[m] = (1 - a) * stack[m] + a * pl[m]
            res[k][a] = round(np.abs(mix - y).mean(), 3)
        print(k, res[k], flush=True)
    for a in (0, .125, .25, .375, .5):
        print(f'{a}: 대회', round(np.mean([res[k][a] for k in FOLD]), 3), '| 연습', res['prac'][a])
