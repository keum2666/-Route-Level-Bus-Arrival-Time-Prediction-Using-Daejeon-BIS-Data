"""SON30 후보: 평일로 학습한 스태킹 메타를 일요일 행에 적용해 일요일 base로 쓰기.
1단계 21개 일요일 예측(../son16/preds/sun_*.npy: 정답 있는 일요일 아닌 데이터 전부로 학습, 연습·대회 일요일 함께)
+ 같은 21개의 평일 fold 예측으로 메타(정답 − 6개 평균)를 평일 4 fold에서 학습. 일요일 정답은 안 씀.
실행: python experiments/son30/son30_sunstack.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path[:0] = [str(E), str(E / 'son14'), str(E / 'son12'), str(E / 'son15'), str(E / 'son16')]
from common import SUNDAY, load_practice  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta  # noqa: E402
from son16_stack import load  # noqa: E402
from son16_sunday_base import SUN_BASE  # noqa: E402

AVG = ['son15', 'cross', 'h2', 'distmin', 'fill3', 'cross3']
SUN = E / 'son16' / 'preds'


def frame(get):
    X = pd.DataFrame({n: get(n) for n in SUN_BASE})
    X['avg6'] = X[AVG].mean(axis=1)
    X['spread'] = X[SUN_BASE].std(axis=1)
    for n in SUN_BASE:
        X[n] = X[n] - X.avg6
    return X


def stacked_sunday(seeds=3):
    vals = folds()
    Xt = pd.concat([frame(lambda n: load(n, k)) for k in vals])
    yt = np.concatenate([vals[k][1].tt_sec.to_numpy() for k in vals])
    Xs = frame(lambda n: np.load(SUN / f'sun_{n}.npy'))
    add = np.mean([fit_meta(Xt.rename(columns={'avg6': 'avg18'}), yt, s).predict(Xs.rename(columns={'avg6': 'avg18'}))
                   for s in range(seeds)], axis=0)
    return pd.Series(np.clip(Xs.avg6 + add, 0, None).to_numpy(), index=np.load(SUN / 'sun_row_id.npy', allow_pickle=True)), Xs


if __name__ == '__main__':
    p, Xs = stacked_sunday()
    (HERE / 'preds').mkdir(exist_ok=True); p.to_pickle(HERE / 'preds' / 'sun_stack.pkl')
    _, ps = load_practice(); s = ps[ps.date.eq(SUNDAY)]
    y = s.tt_sec.to_numpy(); ids = s.row_id.to_numpy()
    rid = np.load(SUN / 'sun_row_id.npy', allow_pickle=True); pos = pd.Series(np.arange(len(rid)), index=rid).loc[ids].to_numpy()
    e = lambda v: round(float(np.abs(np.asarray(v)[pos] - y).mean()), 3)
    print('연습 일요일 혼자: 평일 메타', e(p.to_numpy()), '| 6개 평균', e(Xs.avg6.to_numpy()))
    for n in ['son15', 'c_all', 'big_lgb', 'q75', 'cat_frac']:
        print(' ', n, e(np.load(SUN / f'sun_{n}.npy')))
