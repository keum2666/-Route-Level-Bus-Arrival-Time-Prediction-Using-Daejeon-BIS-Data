"""SON15 그리드 2: SON14-4 + '이 버스가 평소보다 몇 % 느린가'(win/trip_factor), 구간 중간 시각. 검증은 son15_grid.py와 같음."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae
from son14_minute2 import minute2_features
from son15_grid import ens
from son15_slow import slow_features


def fit(learn, rows, mcols, scols):
    def x(f):
        z = base_features(f).join(minute2_features(learn, f)[mcols])
        return z.join(slow_features(learn, f)[scols]) if scols else z
    a, b = as_category(x(learn), x(rows))
    return ens(a, learn.tt_sec, b)


CONFIGS = [('SON14-4', ['frac_hour2'], []),
           ('+ trip_factor', ['frac_hour2'], ['trip_factor']),
           ('+ win_factor, trip_factor', ['frac_hour2'], ['win_factor', 'trip_factor']),
           ('frac_mid2 + trip_factor', ['frac_mid2'], ['trip_factor'])]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    out = []
    for name, mc, sc in CONFIGS:
        s = {k: mae(r.tt_sec, fit(l, r, mc, sc)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
