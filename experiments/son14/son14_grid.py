"""SON14 그리드: 운행 피처 조합 × 모델 설정을 두 검증에서 비교(LightGBM + XGBoost 평균만, CatBoost·회차 섞기 전).

검증: 대회 학습 4일을 하루씩 빼는 4-fold(월·화·수·토) + 연습용 월·화·수·토 학습 → 목·금
실행: python experiments/son14/son14_grid.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_features import TRIP_COLS, add_trips, trip_features

FINE = ['th_cum_dist', 'th_rev_dist']


def fine_features(df):
    """시가 바뀐 지점부터 누적 거리(=그 시간대 안에서 얼마나 지났나)와 다음 경계까지 남은 거리."""
    d = add_trips(df)
    th = d.groupby(['trip', 'arrive_hour']).dist_m
    r = pd.DataFrame(index=d.index)
    r['th_cum_dist'] = th.cumsum() - d.dist_m
    r['th_rev_dist'] = th.transform('sum') - th.cumsum()
    return r.reindex(df.index)


def feats(f, cols):
    x = base_features(f)
    if cols:
        t = trip_features(f).join(fine_features(f))
        x = x.join(t[cols])
    return x


def run(learn, rows, cols, lgb_kw=None, xgb_kw=None, which=('lgb', 'xgb')):
    a, b = as_category(feats(learn, cols), feats(rows, cols))
    p = []
    if 'lgb' in which:
        p.append(make_lgbm(**{'min_child_samples': 10, **(lgb_kw or {})}).fit(a, learn.tt_sec).predict(b))
    if 'xgb' in which:
        p.append(make_xgb(**(xgb_kw or {})).fit(a, learn.tt_sec).predict(b))
    return np.mean(p, axis=0)


CONFIGS = [
    ('기준 (운행 피처 없음)', [], {}, {}, ('lgb', 'xgb')),
    ('운행 12', TRIP_COLS, {}, {}, ('lgb', 'xgb')),
    ('운행 12 + 시간대 안 위치 2', TRIP_COLS + FINE, {}, {}, ('lgb', 'xgb')),
    ('시간대 안 위치 2 + th_kind', FINE + ['th_kind'], {}, {}, ('lgb', 'xgb')),
    ('운행 12, LGB mcs 30', TRIP_COLS, {'min_child_samples': 30}, {}, ('lgb', 'xgb')),
    ('운행 12, 열 샘플 0.5', TRIP_COLS, {'colsample_bytree': .5}, {'colsample_bytree': .5}, ('lgb', 'xgb')),
    ('기준 LGB만', [], {}, {}, ('lgb',)),
    ('운행 12 LGB만', TRIP_COLS, {}, {}, ('lgb',)),
    ('기준 XGB만', [], {}, {}, ('xgb',)),
    ('운행 12 XGB만', TRIP_COLS, {}, {}, ('xgb',)),
]

if __name__ == '__main__':
    c_train, _ = load_contest()
    p_train, p_test = load_practice()
    # 대회 4-fold: 학습일 하루씩 빼기 + 연습용 목·금(실제 제출과 같은 4일 학습 조건)
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, cols, lk, xk, which in CONFIGS:
        s = {k: mae(r.tt_sec, run(l, r, cols, lk, xk, which)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        s['대회4fold'] = np.mean([s['월'], s['화'], s['수'], s['토']])
        rows.append(pd.Series(s, name=name))
        print(name, ' '.join(f'{k} {v:.3f}' for k, v in s.items()), flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())
