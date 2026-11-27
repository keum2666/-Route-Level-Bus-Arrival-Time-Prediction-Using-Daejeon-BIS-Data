"""SON24 목·금 후보 확인: 대회 월·화·수 하루씩 빼기 + 연습 목·금 모두에서 회차 행 0.5 섞기.
SON22 스태킹 fold 예측(son22_stack.run)과 회차 전용 모델(그 날 빼고 학습)을 비교.
실행: python experiments/son24/son24_laymix2.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son19'), str(HERE.parent / 'son22')]
import son19_stack  # noqa: E402,F401
from common import SUNDAY  # noqa: E402
from son15_grid import folds  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_layover import fit_pred, frames, seq_features, stop_median  # noqa: E402
from son22_stack import run  # noqa: E402
from son22_stack3 import cache_for  # noqa: E402

FOLD = {'mon': ('c', '2024-09-23'), 'tue': ('c', '2024-09-24'), 'wed': ('c', '2024-09-25')}


def layover_preds(allf, X, src, dates):
    """allf 중 (src, dates) 회차 행을 그 날짜(같은 src)와 연습 일요일을 빼고 학습해 예측."""
    lay = allf.lay
    hold = lay & allf.src.eq(src) & allf.date.isin(dates)
    out = {}
    for dte in dates:
        h = hold & allf.date.eq(dte)
        learn = lay & ~(allf.src.eq(src) & allf.date.eq(dte)) & ~(allf.src.eq('p') & allf.date.eq(SUNDAY))
        for dd in allf.loc[learn | h, 'date'].unique():
            for s in ('c', 'p'):
                r = (learn | h) & allf.date.eq(dd) & allf.src.eq(s)
                if r.any():
                    base = learn & ~(allf.date.eq(dd) & allf.src.eq(s))
                    X.loc[r, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(allf[base], allf[r]).to_numpy()
        cols = [c for c in X.columns if c != 'y']
        out[dte] = (h, fit_pred(learn, h, X, cols))
    return out


if __name__ == '__main__':
    vals = folds()
    o, l, P = run(cache_for(NAMES, vals), vals)
    print('SON22', o, flush=True)
    allf = frames()
    X = seq_features(allf); X['y'] = allf.tt_sec
    for c in ('stop_med', 'stop_q25', 'stop_q75'):
        X[c] = np.nan
    res = {}
    for k, rows_ in [(k, vals[k][1]) for k in vals]:
        src, dates = FOLD.get(k, ('p', ['2024-09-26', '2024-09-27']))
        dates = [dates] if isinstance(dates, str) else dates
        lp = layover_preds(allf, X, src, dates)
        stack = P[k].copy(); y = rows_.tt_sec.to_numpy()
        m = rows_.from_name.eq(rows_.to_name).to_numpy()
        pl = np.full(len(rows_), np.nan)
        for dte, (h, p) in lp.items():
            pos = np.flatnonzero(m & rows_.date.eq(dte).to_numpy())
            assert len(pos) == len(p)
            pl[pos] = p
        res[k] = {}
        for a in (0, .25, .5, .75):
            mix = stack.copy(); mix[m] = (1 - a) * stack[m] + a * pl[m]
            res[k][a] = (round(np.abs(mix - y).mean(), 3), round(np.abs(mix[m] - y[m]).mean(), 1))
        print(k, res[k], flush=True)
    for a in (0, .25, .5, .75):
        print(f'섞기 {a}: 대회 평균', round(np.mean([res[k][a][0] for k in FOLD]), 3), '| 연습', res['prac'][a][0])
