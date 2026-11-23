"""SON14 그리드 3: 대회 평일 fold를 올리는 후보. 교안 CURRICULUM '학습 방식: 노선별 개별 모델' 등.

검증: 대회 학습 4일 하루씩 빼기(평일 3-fold 평균을 주 지표로) + 연습용 목·금(참고)
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_grid import FINE, feats


def fit(learn, rows, cols=(), lgb_kw=None, xgb_kw=None, weight=None, seeds=(0,)):
    a, b = as_category(feats(learn, list(cols)), feats(rows, list(cols)))
    p = []
    for s in seeds:
        p.append(make_lgbm(**{'min_child_samples': 10, 'random_state': s, **(lgb_kw or {})})
                 .fit(a, learn.tt_sec, sample_weight=weight).predict(b))
        p.append(make_xgb(**{'random_state': s, **(xgb_kw or {})}).fit(a, learn.tt_sec, sample_weight=weight).predict(b))
    return np.mean(p, axis=0)


def per_route(learn, rows, **kw):
    out = np.zeros(len(rows))
    for r in rows.route_id.unique():
        m = (rows.route_id == r).to_numpy()
        out[m] = fit(learn[learn.route_id == r], rows[m], **kw)
    return out


def sat_weight(learn, w):
    return np.where(learn.date.eq('2024-09-28'), w, 1.0)


CONFIGS = [
    ('기준 (SON13 앙상블)', lambda l, r: fit(l, r)),
    ('노선별 개별 모델', lambda l, r: per_route(l, r)),
    ('전체 50% + 노선별 50%', lambda l, r: (fit(l, r) + per_route(l, r)) / 2),
    ('학습률 절반, 트리 2배', lambda l, r: fit(l, r, lgb_kw={'learning_rate': .05, 'n_estimators': 1576},
                                         xgb_kw={'learning_rate': .04, 'n_estimators': 1762})),
    ('시드 3개 평균', lambda l, r: fit(l, r, seeds=(0, 1, 2))),
    ('토요일 가중치 0.5', lambda l, r: fit(l, r, weight=sat_weight(l, .5))),
]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, fn in CONFIGS:
        s = {k: mae(r.tt_sec, fn(l, r)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        rows.append(pd.Series(s, name=name)); print(name, {k: round(v, 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())
