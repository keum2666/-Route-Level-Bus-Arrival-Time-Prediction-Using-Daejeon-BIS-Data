"""SON19 1단계: son16_grid의 모든 후보 모델을 대회 전체 학습(월·화·수·토)으로 학습해 대회 목·금 테스트를 예측·저장.
폴드 예측(월·화·수·연습)은 experiments/son16/preds에 이미 있음.
실행: python experiments/son19/son19_basepreds.py [config ...]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son16',
          ROOT / 'experiments' / 'son18', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from son11 import SUNDAY  # noqa: E402
from son16_grid import CONFIGS  # noqa: E402

OUT = HERE / 'preds'
BASE = ['big_lgb', 'c_all', 'c_peak', 'c_service', 'cat_frac', 'cross', 'cross3', 'cross5', 'cross_prac',
        'cross_prac3', 'dart', 'deep_xgb', 'distmin', 'distmin3', 'et', 'fill3', 'fill5', 'h2', 'h3', 'huber',
        'plus_prac', 'plus_prac3', 'rf', 'seed1', 'seed13', 'son15', 'te10', 'te20',
        'q10', 'q25', 'q75', 'q90', 'l2']   # 분위수·평균(L2) 모델: 메타 모델에 분포 모양을 알려줌


def weekday_rows():
    _, _, train, test, _, _ = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                 ROOT / 'submissions')
    return train, test[test.date.ne(SUNDAY)]


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    train, rows = weekday_rows()
    np.save(OUT / 'row_id.npy', rows.row_id.to_numpy())
    for name in sys.argv[1:] or BASE:
        if (OUT / f'{name}_test.npy').exists():
            continue
        np.save(OUT / f'{name}_test.npy', np.asarray(CONFIGS[name](train, rows)))
        print(name, 'done', flush=True)
