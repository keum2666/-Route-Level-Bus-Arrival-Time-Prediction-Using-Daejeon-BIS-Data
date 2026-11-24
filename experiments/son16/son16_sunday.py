"""SON16 일요일 실험: 대회 학습 + 연습용 전체(일요일 정답 포함)를 한 모델로 학습하고 일요일 표시를 넣음.

검증: 연습용 노선 하나의 일요일을 빼고 학습 → 그 노선 일요일 예측(대회 노선 일요일을 맞히는 상황과 같음).
비교 기준: SON15 일요일(같은 노선 제외 검증) 27.330 (1: 33.314, 102: 26.832, 511: 24.697, 605: 26.866).
실행: python experiments/son16/son16_sunday.py [config ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from common import SUNDAY, as_category, base_features, day_of_week, load_contest, load_practice, mae, \
    make_lgbm, make_xgb  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402

OUT = HERE / 'preds'


def pooled(learn, rows, sun_weight=1.0, time_col='frac_mid2', lgb_kw=None, xgb_kw=None):
    def x(f):
        r = base_features(f).join(minute2_features(learn, f)[[time_col]])
        dow = day_of_week(f)
        r['is_sun'] = (dow == 6).astype(int)
        r['is_sat'] = (dow == 5).astype(int)
        return r
    a, b = as_category(x(learn), x(rows))
    w = np.where(day_of_week(learn) == 6, sun_weight, 1.0)
    lgb = make_lgbm(**{'min_child_samples': 5, **(lgb_kw or {})}).fit(a, learn.tt_sec, sample_weight=w)
    xgb = make_xgb(**{'max_depth': 8, **(xgb_kw or {})}).fit(a, learn.tt_sec, sample_weight=w)
    return np.mean([lgb.predict(b), xgb.predict(b)], axis=0)


CONFIGS = {
    'pool': lambda l, r: pooled(l, r),
    'pool_w3': lambda l, r: pooled(l, r, sun_weight=3.0),
}


def folds(with_contest=True):
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    sun = p_test.date.eq(SUNDAY)
    for route in sorted(p_test.route_nm.unique()):
        hold = sun & p_test.route_nm.eq(route)
        parts = ([c_train] if with_contest else []) + [p_train, p_test[~hold]]
        yield route, pd.concat(parts, ignore_index=True), p_test[hold].reset_index(drop=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or CONFIGS:
        res, ae = {}, []
        for route, learn, rows in folds():
            p = CONFIGS[name](learn, rows)
            np.save(OUT / f'sun_{name}_{route}.npy', p)
            res[route] = round(mae(rows.tt_sec, p), 3); ae.append(np.abs(rows.tt_sec - p))
        print(name, '일요일', round(float(pd.concat(ae).mean()), 3), res, flush=True)
