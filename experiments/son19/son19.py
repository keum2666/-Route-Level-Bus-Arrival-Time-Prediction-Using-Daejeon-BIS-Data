"""SON19 — 목·금: 스태킹. 일요일은 SON15(= SON18) 그대로.

1단계: son16_grid 후보 33개(SON18의 14개 + 조합·큰 모델·dart·huber·RF·ET·CatBoost·TE + 분위수 10/25/75/90% + L2 평균).
       테스트 예측은 son19_basepreds.py로 대회 월·화·수·토 전체 학습.
2단계: LightGBM(L1, 잎 31, 600트리, 학습률 0.03, mcs 100, 시드 3개 평균)이 'SON18 14개 평균에 더할 값'을 학습.
       입력 = 33개 예측 + SON18 평균 + 33개의 흩어짐. 메타 학습 데이터 = 날짜 fold 예측(대회 월·화·수 + 연습 목·금).
검증(son19_stack.py, 메타도 평가일을 빼고 학습): 대회 평일 3-fold SON18 23.044 → 22.905~22.909, 연습 목·금 25.922 → 25.853.
실행: python experiments/son19/son19_basepreds.py && python experiments/son19/son19.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15',
          ROOT / 'experiments' / 'son16', ROOT / 'experiments' / 'son18', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son15 import sunday  # noqa: E402
from son16_grid import folds  # noqa: E402
from son19_basepreds import BASE, OUT  # noqa: E402
from son19_stack import FOLD_PRED, fit_meta, meta_frame  # noqa: E402

META_FOLDS = ['mon', 'tue', 'wed', 'prac']


def thu_fri(rows):
    assert (np.load(OUT / 'row_id.npy', allow_pickle=True) == rows.row_id.to_numpy()).all()
    vals = folds()
    xs = [meta_frame(vals[k][1], lambda n, k=k: np.load(FOLD_PRED / f'{n}_{k}.npy')) for k in META_FOLDS]
    X = pd.concat(xs); y = np.concatenate([vals[k][1].tt_sec.to_numpy() for k in META_FOLDS])
    Xs = meta_frame(rows, lambda n: np.load(OUT / f'{n}_test.npy'))
    add = np.mean([fit_meta(X, y, s).predict(Xs) for s in range(3)], axis=0)
    print('SON18 평균에 더한 값: 평균', round(add.mean(), 3), '절댓값 평균', round(np.abs(add).mean(), 3))
    return np.clip(Xs.avg18.to_numpy() + add, 0, None)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    pred = pd.Series(np.nan, index=test.index)
    sun_pred, sun = sunday(train, test, prior)
    pred.loc[sun] = sun_pred
    weekday = ~sun
    pred.loc[weekday] = thu_fri(test.loc[weekday])
    assert pred.notna().all()
    print(f'목·금 {weekday.sum():,}행 / 일요일 {sun.sum():,}행')
    contest_train, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON19')


if __name__ == '__main__':
    main()
