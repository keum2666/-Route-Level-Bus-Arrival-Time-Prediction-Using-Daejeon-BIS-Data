"""SON14 그리드 2: '시간대 안 위치' 조합의 변형 비교. 검증은 son14_grid.py와 같음(대회 4-fold + 연습용 목·금)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, load_contest, load_practice, mae
from son14_grid import FINE, run

CONFIGS = [
    ('시간대 안 위치 2만', FINE, {}),
    ('위치 2 + th_kind + th_n', FINE + ['th_kind', 'th_n'], {}),
    ('위치 2 + th_kind + trip_pos', FINE + ['th_kind', 'trip_pos'], {}),
    ('위치 2 + th_kind, LGB mcs 30', FINE + ['th_kind'], {'min_child_samples': 30}),
]
if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, cols, lk in CONFIGS:
        s = {k: mae(r.tt_sec, run(l, r, cols, lk)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']]); s['대회4fold'] = np.mean([s[k] for k in '월화수토'])
        rows.append(pd.Series(s, name=name)); print(name, {k: round(v, 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())
