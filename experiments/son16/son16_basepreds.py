"""SON16 새 1단계 모델(trip, plain, cat3, lgb1, xgb1)을 대회 월·화·수·토 전체로 학습해 대회 목·금 테스트 예측.
SON15의 33개 테스트 예측은 experiments/son15/preds에 있음. 실행: python experiments/son16/son16_basepreds.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15',
          ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
from son15_basepreds import weekday_rows  # noqa: E402
from son16_grid import NEW, OUT  # noqa: E402

ADDED = ['trip', 'plain', 'cat3', 'lgb1', 'xgb1']

if __name__ == '__main__':
    train, rows = weekday_rows()
    np.save(OUT / 'row_id.npy', rows.row_id.to_numpy())
    for name in ADDED:
        if not (OUT / f'{name}_test.npy').exists():
            np.save(OUT / f'{name}_test.npy', np.asarray(NEW[name](train, rows)))
            print(name, 'done', flush=True)
