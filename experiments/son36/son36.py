"""SON36 제출 CSV(프라이빗 보험용): 목·금 = 0.75 × SON33 + 0.25 × 로그 목표 메타(SON31 구조, 잎 31, 2회차 all).
로그 메타: 목표 log(정답) − log(avg18), 가중치 avg18(../son32/son32_round2.py log). 회차 행은 SON25처럼 0.25 회차 모델 섞기.
검증(휴게 섞기 전): SON33 대회 22.631 / 연습 25.634 → 0.25 섞기 약 22.638 / 25.597. 일요일 = SON33(=SON28).
실행: python experiments/son36/son36.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'son27'))
import son27  # noqa: E402  (경로 설정 포함)
from son27 import FOLDS, meta, r2_features  # noqa: E402
import son11, son12, son18, son22, son25  # noqa: E402,E401
from common import load_contest, write_submission  # noqa: E402
from son15_grid import folds  # noqa: E402
from son16_stack import meta_x  # noqa: E402
from son18_block import NAMES  # noqa: E402
import son15_stack  # noqa: E402

W_LOG = 0.25


class LogMeta:
    def __init__(self, X, y, seed):
        a = X.avg18.clip(lower=5).to_numpy()
        self.m = son15_stack.make_lgbm(**{**son15_stack.META, 'random_state': seed}).fit(
            X, np.log1p(np.clip(y, 0, None)) - np.log1p(a), sample_weight=a)

    def predict(self, X):
        a = X.avg18.clip(lower=5).to_numpy()
        return np.expm1(np.log1p(a) + self.m.predict(X)) - X.avg18.to_numpy()


son27.fit_meta = lambda X, y, seed=0, **kw: LogMeta(X, y, seed)


def thu_fri_log(rows):
    vals = folds()
    X = {k: son22.with_more(meta_x(NAMES, k), vals[k][1]) for k in FOLDS}
    y = {k: vals[k][1].tt_sec.to_numpy() for k in FOLDS}
    Xs = son22.with_more(meta_x(NAMES, None, get=son18.test_pred), rows)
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
    w = thu_fri_log(wk)
    pl, m = son25.layover_weekday(wk)
    w[m] = (1 - son25.A_LAY) * w[m] + son25.A_LAY * pl[m]
    (HERE / 'preds').mkdir(exist_ok=True); np.save(HERE / 'preds' / 'logmeta_thufri.npy', w)
    prev = pd.read_csv(ROOT / 'submissions' / 'SON33_submission.csv').set_index('row_id').tt_sec
    base = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred = base.copy()
    pred.loc[~sun] = np.round((1 - W_LOG) * base.loc[~sun].to_numpy() + W_LOG * w, 1)
    d = (pred - base).abs()
    print(f'로그 메타 혼자 vs SON33 목·금 평균 {np.abs(w - base.loc[~sun].to_numpy()).mean():.2f}초')
    print(f'SON33 대비 목·금 평균 {d[~sun].mean():.2f}초(최대 {d[~sun].max():.1f}) | 일요일 최대 {d[sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON36', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()
