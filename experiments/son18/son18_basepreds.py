"""SON18 새 1단계 모델 6개를 대회 월·화·수·토 전체로 학습해 대회 목·금 테스트 예측.
SON15~17의 테스트 예측은 각 폴더 preds에 있음. 실행: python experiments/son18/son18_basepreds.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15', ROOT / 'experiments' / 'son17',
          ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
from son15_basepreds import weekday_rows  # noqa: E402
from son18_grid import NEW, OUT  # noqa: E402

ADDED = ['pace', 'vehdir', 'noseg_veh', 'veh_seed', 'rdir', 'et_veh']

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    train, rows = weekday_rows()
    np.save(OUT / 'row_id.npy', rows.row_id.to_numpy())
    for name in ADDED:
        if not (OUT / f'{name}_test.npy').exists():
            np.save(OUT / f'{name}_test.npy', np.asarray(NEW[name](train, rows)))
            print(name, 'done', flush=True)
