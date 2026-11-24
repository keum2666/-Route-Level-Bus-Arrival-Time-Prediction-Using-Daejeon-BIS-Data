"""SON16 일요일 1단계: 정답 있는 일요일 아닌 데이터 전부(대회 월·화·수·토 + 연습 월·화·수·토·목·금)로 학습해
연습 일요일(정답 있음, 메타 학습·검증용)과 대회 일요일(제출용)을 한 번에 예측. 대회·연습은 노선이 겹치지 않음.
모델은 son15_grid의 1단계 모델들. 예측은 preds/sun_{이름}.npy, 행 순서는 preds/sun_row_id.npy.
실행: python experiments/son16/son16_sunday_base.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE)]
from common import SUNDAY, load_contest, load_practice  # noqa: E402
from son15_grid import CONFIGS  # noqa: E402

OUT = HERE / 'preds'
SUN_BASE = ['son15', 'h2', 'cross', 'distmin', 'fill3', 'cross3', 'fill5', 'c_all', 'te10',
            'big_lgb', 'deep_xgb', 'dart', 'huber', 'q10', 'q25', 'q75', 'q90', 'l2', 'rf', 'et', 'cat_frac']


def sunday_frames():
    ct, cs = load_contest(); pt, ps = load_practice()
    learn = pd.concat([ct, pt, ps[ps.date.ne(SUNDAY)]], ignore_index=True)
    rows = pd.concat([ps[ps.date.eq(SUNDAY)], cs[cs.date.eq(SUNDAY)]], ignore_index=True)
    return learn, rows


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    learn, rows = sunday_frames()
    np.save(OUT / 'sun_row_id.npy', rows.row_id.to_numpy())
    print('학습', len(learn), '예측', len(rows), flush=True)
    for name in sys.argv[1:] or SUN_BASE:
        if (OUT / f'sun_{name}.npy').exists():
            continue
        np.save(OUT / f'sun_{name}.npy', np.asarray(CONFIGS[name](learn, rows)))
        print(name, 'done', flush=True)
