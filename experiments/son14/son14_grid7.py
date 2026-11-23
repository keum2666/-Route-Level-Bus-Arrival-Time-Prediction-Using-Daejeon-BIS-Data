"""SON14 그리드 7: frac_hour 조합 최종 비교. 검증은 그리드 4~6과 같음(대회 4-fold, 평일 3-fold 평균이 주 지표 + 연습용 목·금)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_minute import minute_features
from son14_minute2 import minute2_features

SLOW = ({'learning_rate': .05, 'n_estimators': 1576}, {'learning_rate': .04, 'n_estimators': 1762})


def build(learn, f, cols, drop_hour=False):
    x = base_features(f).join(minute_features(f)).join(minute2_features(learn, f))[
        list(base_features(f).columns) + cols]
    return x.drop(columns='arrive_hour') if drop_hour else x


def fit(learn, rows, cols, drop_hour=False, slow=False):
    a, b = as_category(build(learn, learn, cols, drop_hour), build(learn, rows, cols, drop_hour))
    lk, xk = SLOW if slow else ({}, {})
    return np.mean([make_lgbm(min_child_samples=10, **lk).fit(a, learn.tt_sec).predict(b),
                    make_xgb(**xk).fit(a, learn.tt_sec).predict(b)], axis=0)


CONFIGS = [
    ('frac_hour2만 (개선판)', dict(cols=['frac_hour2'])),
    ('frac_hour + frac_hour2', dict(cols=['frac_hour', 'frac_hour2'])),
    ('frac_hour만, arrive_hour 빼기', dict(cols=['frac_hour'], drop_hour=True)),
    ('frac_hour만 + 학습률 절반', dict(cols=['frac_hour'], slow=True)),
]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, kw in CONFIGS:
        s = {k: mae(r.tt_sec, fit(l, r, **kw)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        rows.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())
