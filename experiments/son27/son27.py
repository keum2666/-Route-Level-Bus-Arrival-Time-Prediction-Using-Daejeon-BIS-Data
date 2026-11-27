"""SON27 제출 CSV.
목·금: 메타 2회차(son27_round2.py). 1회차(SON22 메타) 예측으로 차량 순서·시 블록 피처를 다시 계산해 메타를 한 번 더 학습.
최종 = 0.5 × 2회차(all: 다시 계산한 피처 + 1회차 편차) + 0.5 × 2회차(no_dev: 1회차 편차 빼고).
대회 월·화·수 하루씩 빼기 22.696 → 22.662, 연습 목·금 25.621 → 25.616(4개 모두 개선). 회차 행은 SON25처럼 0.25 회차 모델.
일요일: SON25 그대로.
실행: python experiments/son27/son27.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24', 'son25'):
    sys.path.insert(0, str(ROOT / 'experiments' / p))
sys.path.insert(0, str(ROOT / 'experiments'))
import son11  # noqa: E402
import son12  # noqa: E402
import son18  # noqa: E402
import son22  # noqa: E402
import son25  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta  # noqa: E402
from son16_stack import meta_x  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack import seq  # noqa: E402
from son22_stack2 import block2  # noqa: E402

FOLDS = son18.META_FOLDS
NO_DEV = ['vd_ratio_r1', 'vb_cum_before_r1', 'vb_cum_after_r1', 'vb_other_r1', 'vb_fill_r1', 'nb_prev_r1', 'nb_next_r1']


def r2_features(rows, X, p1, cols=None):
    s = seq(rows, p1)[['vd_ratio']].add_suffix('_r1')
    b = block2(rows, p1)[['vb_cum_before', 'vb_cum_after', 'vb_other', 'vb_fill', 'nb_prev', 'nb_next']].add_suffix('_r1')
    r = pd.concat([s, b], axis=1)
    r['r1_dev'] = p1 - X.avg18.to_numpy()
    return r if cols is None else r[cols]


def meta(Xt, yt, Xv, seeds):
    add = np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(seeds)], axis=0)
    return np.clip(Xv.avg18.to_numpy() + add, 0, None)


def thu_fri(rows):
    vals = folds()
    X = {k: son22.with_more(meta_x(NAMES, k), vals[k][1]) for k in FOLDS}
    y = {k: vals[k][1].tt_sec.to_numpy() for k in FOLDS}
    Xs = son22.with_more(meta_x(NAMES, None, get=son18.test_pred), rows)
    cat = lambda ks: (pd.concat([X[k] for k in ks]), np.concatenate([y[k] for k in ks]))
    p1 = {k: meta(*cat([j for j in FOLDS if j != k]), X[k], 2) for k in FOLDS}
    p1s = meta(*cat(FOLDS), Xs, 3)   # = SON22 목·금
    out = []
    for cols in (None, NO_DEV):
        Xt = pd.concat([pd.concat([X[k], r2_features(vals[k][1], X[k], p1[k], cols)], axis=1) for k in FOLDS])
        yt = np.concatenate([y[k] for k in FOLDS])
        Xv = pd.concat([Xs, r2_features(rows, Xs, p1s, cols)], axis=1)
        out.append(meta(Xt, yt, Xv, 3))
    print('1회차 대비 2회차 평균 차이', [round(float(np.abs(o - p1s).mean()), 2) for o in out])
    return (out[0] + out[1]) / 2


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    for d in (son18.OUT15, son18.OUT16, son18.OUT17, son18.OUT18):
        assert (np.load(d / 'row_id.npy', allow_pickle=True) == test.loc[~sun].row_id.to_numpy()).all()
    wk = test.loc[~sun]
    w = thu_fri(wk)
    pl, m = son25.layover_weekday(wk)
    w[m] = (1 - son25.A_LAY) * w[m] + son25.A_LAY * pl[m]

    prev = pd.read_csv(ROOT / 'submissions' / 'SON25_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[~sun] = np.round(w, 1)
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON25 대비 목·금 평균 {d[~sun].mean():.2f}초(최대 {d[~sun].max():.1f}) | 일요일 최대 {d[sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON27', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()
