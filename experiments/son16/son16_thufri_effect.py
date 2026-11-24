"""목·금 요일 효과: 연습용 목·금(대회 테스트와 같은 날짜, 정답 있음)이 연습용 월·화·수보다 시간대별로 얼마나 다른가.
같은 구간·시 월·화·수 중앙값 대비 로그 비율의 중앙값·평균. 대회 학습에는 목·금이 없어 모델이 모르는 부분.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_practice  # noqa: E402

SEG = ['route_id', 'direction', 'from_stop', 'to_stop']
p_train, p_test = load_practice()
wd = p_train[p_train.date.isin(['2024-09-23', '2024-09-24', '2024-09-25'])]
typ = wd.groupby(SEG + ['arrive_hour']).tt_sec.median().rename('typ')
rows = []
for d, nm in [('2024-09-23', '월'), ('2024-09-24', '화'), ('2024-09-25', '수'), ('2024-09-26', '목'), ('2024-09-27', '금')]:
    src = pd.concat([p_train, p_test])
    x = src[src.date.eq(d)]
    if nm in '월화수':   # 자기 날짜 제외 중앙값
        o = wd[wd.date.ne(d)].groupby(SEG + ['arrive_hour']).tt_sec.median().rename('typ')
    else:
        o = typ
    x = x.join(o, on=SEG + ['arrive_hour']).dropna(subset=['typ'])
    x['lr'] = np.log(x.tt_sec.clip(lower=5) / x.typ.clip(lower=5))
    x['band'] = pd.cut(x.arrive_hour, [0, 6, 9, 16, 19, 24], labels=['~6', '7-9', '10-16', '17-19', '20~'])
    rows.append(x.groupby('band', observed=True).lr.mean().rename(nm))
    rows[-1]['전체'] = x.lr.mean()
print('월·화·수 중앙값 대비 평균 로그 비율(+면 더 오래 걸림)')
print(pd.DataFrame(rows).round(3).to_string())
