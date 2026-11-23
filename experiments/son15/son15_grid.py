"""SON15 그리드: SON14-4(frac_hour2, 퍼블릭 24.219)의 '몇 분쯤' 추정을 더 정밀하게.

LightGBM + XGBoost 평균만 비교(CatBoost·회차 섞기 전). 주 지표는 대회 평일 3-fold(월·화·수 하루씩 빼기).
연습용 목·금은 참고.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14'))
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_minute2 import minute2_features


def ens(a, y, b):
    return np.mean([make_lgbm(min_child_samples=10).fit(a, y).predict(b), make_xgb().fit(a, y).predict(b)], axis=0)


def x_of(learn, f, cols, expected=None):
    return base_features(f).join(minute2_features(learn, f, expected)[cols])


def one_pass(learn, rows, cols):
    a, b = as_category(x_of(learn, learn, cols), x_of(learn, rows, cols))
    return ens(a, learn.tt_sec, b)


def two_pass(learn, rows, oof=False):
    """1단계(SON14-4식) 예측을 예상 소요 초로 써서 분을 다시 추정 → 2단계 모델."""
    p_rows = one_pass(learn, rows, ['frac_hour2'])
    if oof:   # 학습 행은 그 날을 뺀 모델로 예측(테스트와 같은 조건)
        p_learn = pd.Series(np.nan, index=learn.index)
        for d in learn.date.unique():
            m = learn.date.eq(d)
            p_learn[m] = one_pass(learn[~m], learn[m], ['frac_hour2'])
        p_learn = p_learn.to_numpy()
    else:
        p_learn = one_pass(learn, learn, ['frac_hour2'])
    a, b = as_category(x_of(learn, learn, ['frac_hour2'], p_learn), x_of(learn, rows, ['frac_hour2'], p_rows))
    return ens(a, learn.tt_sec, b)


def true_train(learn, rows):
    """학습 행은 실제 통행시간으로 분을 계산, 평가 행은 중앙값으로 추정."""
    a, b = as_category(x_of(learn, learn, ['frac_hour2'], learn.tt_sec.to_numpy()), x_of(learn, rows, ['frac_hour2']))
    return ens(a, learn.tt_sec, b)


CONFIGS = [
    ('SON14-4 (frac_hour2)', lambda l, r: one_pass(l, r, ['frac_hour2'])),
    ('+ 경계로부터 경과 초', lambda l, r: one_pass(l, r, ['frac_hour2', 'sec_from_boundary'])),
    ('구간 중간 시각 (frac_mid2)', lambda l, r: one_pass(l, r, ['frac_mid2'])),
    ('frac_hour2 + frac_mid2', lambda l, r: one_pass(l, r, ['frac_hour2', 'frac_mid2'])),
    ('학습 행은 실제 시각', true_train),
    ('2단계 분 추정', lambda l, r: two_pass(l, r)),
    ('2단계 분 추정, 날짜 OOF', lambda l, r: two_pass(l, r, oof=True)),
]

if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    out = []
    for name, fn in CONFIGS:
        s = {k: mae(r.tt_sec, fn(l, r)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
