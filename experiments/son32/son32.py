"""SON32 제출 CSV. 일요일 = SON28. 목·금 = SON31(메타 2회차 all) + 메타 잎 63 + 그날 혼잡 지수(../son29/son29_dayjam.py). 원래 SON31: 'all'(1회차로 다시 계산한 피처 7개 + 1회차 편차)만 사용.
검증(../son27/son27_round2.py): 대회 월·화·수 22.696 → 22.653(SON27 반반 22.662), 연습 목·금 25.621 → 25.641(나빠짐).
퍼블릭은 대회 노선이라 대회 쪽 검증을 믿어 보는 확인용 제출. 회차 행은 SON25처럼 0.25 회차 모델.
실행: python experiments/son31/son31.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'son27'))
sys.path.insert(0, str(ROOT / 'experiments' / 'son29'))
import son27  # noqa: E402  (경로 설정 포함)
from son27 import FOLDS, meta, r2_features  # noqa: E402
import son11, son12, son18, son22, son25  # noqa: E402,E401
from common import load_contest, write_submission  # noqa: E402
from son15_grid import folds  # noqa: E402
from son16_stack import meta_x  # noqa: E402
from son18_block import NAMES  # noqa: E402
import son15_stack  # noqa: E402
from son29_dayjam import dayjam  # noqa: E402

son15_stack.META['num_leaves'] = 63


def more(X, rows):
    X = son22.with_more(X, rows)
    return pd.concat([X, dayjam(rows, X.avg18.to_numpy())], axis=1)


def thu_fri_all(rows):
    vals = folds()
    X = {k: more(meta_x(NAMES, k), vals[k][1]) for k in FOLDS}
    y = {k: vals[k][1].tt_sec.to_numpy() for k in FOLDS}
    Xs = more(meta_x(NAMES, None, get=son18.test_pred), rows)
    cat = lambda ks: (pd.concat([X[k] for k in ks]), np.concatenate([y[k] for k in ks]))
    p1 = {k: meta(*cat([j for j in FOLDS if j != k]), X[k], 2) for k in FOLDS}
    p1s = meta(*cat(FOLDS), Xs, 3)
    Xt = pd.concat([pd.concat([X[k], r2_features(vals[k][1], X[k], p1[k])], axis=1) for k in FOLDS])
    Xv = pd.concat([Xs, r2_features(rows, Xs, p1s)], axis=1)
    return meta(Xt, np.concatenate([y[k] for k in FOLDS]), Xv, 3)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    wk = test.loc[~sun]
    w = thu_fri_all(wk)
    pl, m = son25.layover_weekday(wk)
    w[m] = (1 - son25.A_LAY) * w[m] + son25.A_LAY * pl[m]
    prev = pd.read_csv(ROOT / 'submissions' / 'SON31_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[~sun] = np.round(w, 1)
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON31 대비 목·금 평균 {d[~sun].mean():.2f}초(최대 {d[~sun].max():.1f}) | 일요일 최대 {d[sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON32', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()
