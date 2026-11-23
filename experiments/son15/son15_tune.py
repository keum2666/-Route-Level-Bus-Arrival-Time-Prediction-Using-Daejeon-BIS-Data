"""SON15 튜닝 A: SON14-4 피처(SON1 19개 + frac_hour2)에서 LightGBM·XGBoost 설정 비교. 대회 평일 3-fold + 연습용 목·금."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, load_contest, load_practice, mae, make_lgbm, make_xgb
from son15_grid import x_of

CONFIGS = [
    ('SON14-4 (lgb 잎127 mcs10, xgb 깊이7)', {}, {}),
    ('lgb mcs 5', {'min_child_samples': 5}, {}),
    ('lgb mcs 20', {'min_child_samples': 20}, {}),
    ('lgb 잎 255', {'num_leaves': 255}, {}),
    ('xgb 깊이 8', {}, {'max_depth': 8}),
    ('xgb 깊이 9', {}, {'max_depth': 9}),
    ('둘 다 학습률 절반·트리 2배', {'learning_rate': .05, 'n_estimators': 1576}, {'learning_rate': .04, 'n_estimators': 1762}),
]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    cache = {k: as_category(x_of(l, l, ['frac_hour2']), x_of(l, r, ['frac_hour2'])) for k, (l, r) in vals.items()}
    out = []
    for name, lk, xk in CONFIGS:
        s = {}
        for k, (l, r) in vals.items():
            a, b = cache[k]
            s[k] = mae(r.tt_sec, np.mean([make_lgbm(**{'min_child_samples': 10, **lk}).fit(a, l.tt_sec).predict(b),
                                         make_xgb(**xk).fit(a, l.tt_sec).predict(b)], axis=0))
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
