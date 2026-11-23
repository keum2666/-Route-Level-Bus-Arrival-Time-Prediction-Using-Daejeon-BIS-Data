"""SON15 목·금 후보 조합 확인(LightGBM + XGBoost만, CatBoost·회차 중앙값 없음). 대회 평일 3-fold + 연습용 목·금."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, load_contest, load_practice, mae, make_lgbm, make_xgb
from son15_grid import x_of

CONFIGS = [
    ('frac_hour2, 기본 설정 (SON14-4 앙상블만)', ['frac_hour2'], {}, {}),
    ('frac_mid2', ['frac_mid2'], {}, {}),
    ('frac_hour2, mcs 5 + xgb 깊이 8', ['frac_hour2'], {'min_child_samples': 5}, {'max_depth': 8}),
    ('frac_mid2, mcs 5 + xgb 깊이 8', ['frac_mid2'], {'min_child_samples': 5}, {'max_depth': 8}),
    ('frac_mid2, mcs 5', ['frac_mid2'], {'min_child_samples': 5}, {}),
]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    out = []
    for name, cols, lk, xk in CONFIGS:
        s = {}
        for k, (l, r) in vals.items():
            a, b = as_category(x_of(l, l, cols), x_of(l, r, cols))
            s[k] = mae(r.tt_sec, np.mean([make_lgbm(**{'min_child_samples': 10, **lk}).fit(a, l.tt_sec).predict(b),
                                         make_xgb(**xk).fit(a, l.tt_sec).predict(b)], axis=0))
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
