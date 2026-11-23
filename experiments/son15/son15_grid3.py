"""SON15 그리드 3: SON14-4 + 앞차 간격. 검증은 son15_grid.py와 같음(대회 평일 3-fold + 연습용 목·금)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae
from son14_minute2 import minute2_features
from son15_grid import ens
from son15_headway import headway_features


def fit(learn, rows, hcols):
    def x(f):
        z = base_features(f).join(minute2_features(learn, f)[['frac_hour2']])
        return z.join(headway_features(learn, f)[hcols]) if hcols else z
    a, b = as_category(x(learn), x(rows))
    return ens(a, learn.tt_sec, b)


CONFIGS = [('SON14-4', []), ('+ 앞차 간격', ['headway_prev']), ('+ 앞차·뒤차 간격', ['headway_prev', 'headway_next']),
           ('+ 앞차 간격 ÷ 배차간격', ['headway_ratio']), ('+ 앞차·뒤차 + 비율', ['headway_prev', 'headway_next', 'headway_ratio'])]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    out = []
    for name, hc in CONFIGS:
        s = {k: mae(r.tt_sec, fit(l, r, hc)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
