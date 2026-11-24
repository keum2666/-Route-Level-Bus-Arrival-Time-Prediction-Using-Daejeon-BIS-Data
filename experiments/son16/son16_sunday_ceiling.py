"""일요일 상한: 연습용 일요일 운행을 절반 나눠, 절반의 정답을 학습에 넣으면 나머지 절반을 얼마나 맞히나.
SON15 일요일(노선 제외 검증 예측)과 같은 행에서 비교. 일요일에 남은 여지를 재려는 실험(제출용 아님).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE)]
from common import SUNDAY, load_practice, mae  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son16_sunday import pooled  # noqa: E402

p_train, p_test = load_practice()
sun = add_trips(p_test[p_test.date.eq(SUNDAY)])
half = sun.trip % 2 == 0
ref = pd.read_parquet(HERE / 'preds' / 'sun_son15.parquet').set_index('row_id').pred
for a_mask, nm in [(half, 'A학습→B'), (~half, 'B학습→A')]:
    learn = pd.concat([p_train, sun[a_mask].drop(columns='trip')], ignore_index=True)
    rows = sun[~a_mask].drop(columns='trip').reset_index(drop=True)
    for w in [1, 5]:
        p = pooled(learn, rows, sun_weight=w)
        print(nm, f'일요일 가중치 {w}', '상한', round(mae(rows.tt_sec, p), 3),
              'SON15 같은 행', round(mae(rows.tt_sec, rows.row_id.map(ref)), 3), flush=True)
