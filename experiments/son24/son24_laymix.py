"""SON24 목·금 후보: 회차 행만 SON22 스태킹 예측과 회차 전용 모델(son22_layover)을 섞기. 연습 목·금으로 확인.
실행: python experiments/son24/son24_laymix.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son22')]
from common import SUNDAY  # noqa: E402
from son22_layover import fit_pred, frames, seq_features, stop_median  # noqa: E402

if __name__ == '__main__':
    allf = frames()
    X = seq_features(allf); X['y'] = allf.tt_sec
    lay = allf.lay
    prac_tf = allf.src.eq('p') & allf.date.isin(['2024-09-26', '2024-09-27'])
    stack = np.load(HERE.parent / 'son22' / 'preds' / 'stack_prac_seq2.npy')   # 연습 목·금 행 순서
    lay_in_tf = lay[prac_tf].to_numpy()
    y_tf = allf.tt_sec[prac_tf].to_numpy()
    cols = [c for c in X.columns if c != 'y'] + ['stop_med', 'stop_q25', 'stop_q75']
    p_lay = np.full(prac_tf.sum(), np.nan)
    for dte in ['2024-09-26', '2024-09-27']:
        hold = lay & allf.src.eq('p') & allf.date.eq(dte)
        learn = lay & ~(allf.src.eq('p') & allf.date.isin([dte, SUNDAY]))
        for dd in allf.loc[learn | hold, 'date'].unique():
            r = (learn | hold) & allf.date.eq(dd)
            src = learn & allf.date.ne(dd) & allf.date.ne(SUNDAY)
            X.loc[r, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(allf[src], allf[r]).to_numpy()
        p = fit_pred(learn, hold, X, cols)
        pos = np.flatnonzero(allf.date[prac_tf].eq(dte).to_numpy() & lay_in_tf)
        p_lay[pos] = p
    m = lay_in_tf
    print('회차 행', m.sum(), '| 스태킹', round(np.abs(stack[m] - y_tf[m]).mean(), 1), '| 전용', round(np.abs(p_lay[m] - y_tf[m]).mean(), 1),
          '| 상관', round(np.corrcoef(stack[m] - y_tf[m], p_lay[m] - y_tf[m])[0, 1], 3))
    base_all = np.abs(stack - y_tf).mean()
    for a in (0.25, 0.5, 0.75):
        mix = stack.copy(); mix[m] = (1 - a) * stack[m] + a * p_lay[m]
        print(f'전용 {a}: 회차', round(np.abs(mix[m] - y_tf[m]).mean(), 1), '| 연습 목·금 전체', round(base_all, 3), '→',
              round(np.abs(mix - y_tf).mean(), 3))
