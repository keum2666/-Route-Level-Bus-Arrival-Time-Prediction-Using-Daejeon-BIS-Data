"""SON15 조합 그리드: 피처 묶음을 자유롭게 섞어 비교. 검증: 대회 평일 3-fold(주 지표) + 연습용 목·금(참고).

묶음: oof(학습 행 예상 소요 초를 다른 날로) · mid(구간 중간 시각 frac_mid2) · slow(버스 느림 지수) · head(앞차·뒤차 간격) · gap(기록 누락) · veh(차량 하루 이력)
실행: python experiments/son15/son15_combo.py "slow" "head" "slow+head" ...   (인자 없으면 기본 목록)
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae
from son14_minute2 import minute2_features
from son15_grid import ens
from son15_slow import slow_features
from son15_headway import headway_features
from son15_more import gap_features, vehicle_features
from son15_oof import expected_oof

GROUPS = {
    'slow': lambda l, f, e: slow_features(l, f, e)[['trip_factor']],
    'head': lambda l, f, e: headway_features(l, f, e)[['headway_prev', 'headway_next']],
    'gap': lambda l, f, e: gap_features(f),
    'veh': lambda l, f, e: vehicle_features(l, f),
}


def features(learn, f, combo):
    parts = combo.split('+') if combo else []
    e = expected_oof(learn, f) if 'oof' in parts else None   # oof: 학습 행 예상 소요 초를 다른 날로 계산
    time_col = 'frac_mid2' if 'mid' in parts else 'frac_hour2'
    x = base_features(f).join(minute2_features(learn, f, e)[[time_col]])
    for p in parts:
        if p not in ('mid', 'oof'):
            x = x.join(GROUPS[p](learn, f, e))
    return x


def fit(learn, rows, combo):
    a, b = as_category(features(learn, learn, combo), features(learn, rows, combo))
    return ens(a, learn.tt_sec, b)


if __name__ == '__main__':
    combos = sys.argv[1:] or ['', 'gap', 'veh']
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    out = []
    for combo in combos:
        s = {k: mae(r.tt_sec, fit(l, r, combo)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        name = combo or 'SON14-4'
        out.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(out).round(3).to_string())
