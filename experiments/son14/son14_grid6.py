"""SON14 그리드 6: '몇 분쯤' 개선판(예상 소요 초 누적 + 꽉 찬 1시간 60분 정규화). 검증은 그리드 4·5와 같음."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_minute import minute_features
from son14_minute2 import minute2_features


def build(learn, f, v1, v2):
    x = base_features(f)
    if v1:
        x = x.join(minute_features(f))
    if v2:
        x = x.join(minute2_features(learn, f))
    return x


def fit(learn, rows, v1, v2):
    a, b = as_category(build(learn, learn, v1, v2), build(learn, rows, v1, v2))
    return np.mean([make_lgbm(min_child_samples=10).fit(a, learn.tt_sec).predict(b),
                    make_xgb().fit(a, learn.tt_sec).predict(b)], axis=0)


CONFIGS = [('몇 분쯤 개선판', False, True), ('몇 분쯤 + 개선판', True, True)]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, v1, v2 in CONFIGS:
        s = {k: mae(r.tt_sec, fit(l, r, v1, v2)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        rows.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())
