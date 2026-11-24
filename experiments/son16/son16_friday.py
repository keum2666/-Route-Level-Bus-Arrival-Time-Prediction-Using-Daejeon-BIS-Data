"""금요일 배율 검증: 연습용 목·금 예측(SON15 설정, 연습용 월·화·수·토 학습)에 시간대별 배율을 곱함.
배율은 노선 하나를 빼고 나머지 노선의 금요일(정답/예측 로그 비율 중앙값)로 구해 뺀 노선에 적용.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import SUNDAY, load_practice, mae  # noqa: E402

BANDS = [0, 9.5, 16, 20, 24]
_, p_test = load_practice()
t = p_test[p_test.date.ne(SUNDAY)].copy()
t['pred'] = np.load(HERE / 'preds' / sys.argv[1] if len(sys.argv) > 1 else HERE / 'preds' / 'son15_prac.npy')
t['band'] = pd.cut(t.arrive_hour, BANDS, right=False, labels=False)
t['lr'] = np.log(t.tt_sec.clip(lower=5) / t.pred.clip(lower=5))
for day, nm in [('2024-09-26', '목'), ('2024-09-27', '금')]:
    x = t[t.date.eq(day)].copy()
    adj = x.pred.copy()
    for r in x.route_nm.unique():
        hold = x.route_nm.eq(r)
        f = np.exp(x[~hold].groupby('band').lr.median())
        adj[hold] = x.pred[hold] * x.band[hold].map(f).fillna(1)
    print(nm, '기존', round(mae(x.tt_sec, x.pred), 3), '시간대 배율', round(mae(x.tt_sec, adj), 3),
          '배율(전체 노선)', np.exp(x.groupby('band').lr.median()).round(3).to_dict())
