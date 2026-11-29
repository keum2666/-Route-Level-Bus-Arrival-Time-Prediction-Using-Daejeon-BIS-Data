"""SON37 제출 CSV: 목·금 = 0.5 × (SON31 구조 + 메타 학습 연습 행 가중치 0.5) + 0.5 × SON32. 일요일 = SON33(=SON28).
SON33의 SON31 절반을 연습 가중치 0.5 버전으로 바꾼 것. 검증(../son32/son32_round2.py pw05, 휴게 섞기 전):
SON33 대회 22.631 / 연습 25.634 → 22.624 / 25.634. 회차 행은 SON25처럼 0.25 회차 모델 섞기.
실행: python experiments/son37/son37.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'son27'))
import son27  # noqa: E402  (경로 설정 포함)
from son27 import FOLDS, r2_features  # noqa: E402
import son11, son12, son18, son22, son25  # noqa: E402,E401
from common import load_contest, write_submission  # noqa: E402
from son15_grid import folds  # noqa: E402
from son16_stack import meta_x  # noqa: E402
from son18_block import NAMES  # noqa: E402
import son15_stack  # noqa: E402

PW = 0.5


def wmeta(Xs, ys, ks, Xv, seeds):
    Xt, yt = pd.concat(Xs), np.concatenate(ys)
    w = np.concatenate([np.full(len(y), PW if k == 'prac' else 1.0) for k, y in zip(ks, ys)])
    add = np.mean([son15_stack.make_lgbm(**{**son15_stack.META, 'random_state': s}).fit(Xt, yt - Xt.avg18, sample_weight=w)
                   .predict(Xv) for s in range(seeds)], axis=0)
    return np.clip(Xv.avg18.to_numpy() + add, 0, None)


def thu_fri_pw(rows):
    vals = folds()
    X = {k: son22.with_more(meta_x(NAMES, k), vals[k][1]) for k in FOLDS}
    y = {k: vals[k][1].tt_sec.to_numpy() for k in FOLDS}
    Xs = son22.with_more(meta_x(NAMES, None, get=son18.test_pred), rows)
    fit = lambda ks, Xv, n: wmeta([X[k] for k in ks], [y[k] for k in ks], ks, Xv, n)
    p1 = {k: fit([j for j in FOLDS if j != k], X[k], 2) for k in FOLDS}
    p1s = fit(FOLDS, Xs, 3)
    X2 = [pd.concat([X[k], r2_features(vals[k][1], X[k], p1[k])], axis=1) for k in FOLDS]
    Xv = pd.concat([Xs, r2_features(rows, Xs, p1s)], axis=1)
    return wmeta(X2, [y[k] for k in FOLDS], FOLDS, Xv, 3)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    wk = test.loc[~sun]
    w = thu_fri_pw(wk)
    pl, m = son25.layover_weekday(wk)
    w[m] = (1 - son25.A_LAY) * w[m] + son25.A_LAY * pl[m]
    (HERE / 'preds').mkdir(exist_ok=True); np.save(HERE / 'preds' / 'pw05_thufri.npy', w)
    get = lambda n: pd.read_csv(ROOT / 'submissions' / f'{n}_submission.csv').set_index('row_id').tt_sec.loc[test.row_id].to_numpy()
    s31, s32, s33 = get('SON31'), get('SON32'), get('SON33')
    pred = pd.Series(s33, index=test.index)
    pred.loc[~sun] = np.round(0.5 * w + 0.5 * s32[~sun.to_numpy()], 1)
    print(f'연습 가중치 버전 vs SON31 목·금 평균 {np.abs(w - s31[~sun.to_numpy()]).mean():.2f}초')
    d = (pred - s33).abs()
    print(f'SON33 대비 목·금 평균 {d[~sun].mean():.2f}초(최대 {d[~sun].max():.1f}) | 일요일 최대 {d[sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON37', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()
