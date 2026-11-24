"""일요일을 직접 배운 1단계 모델: 학습에 연습 일요일 정답을 더함. 검증용 연습 일요일 예측은 그 노선의 일요일을 빼고 학습,
대회 일요일 예측은 연습 일요일 전부를 더해 학습. preds/sun_sa_{이름}.npy(행 순서는 sun_row_id.npy).
실행: python experiments/son16/son16_sunday_aware.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE)]
from son15_grid import CONFIGS  # noqa: E402
from son16_sunday_base import OUT, sunday_frames  # noqa: E402

if __name__ == '__main__':
    learn, rows = sunday_frames()
    prac = rows.row_id.str.startswith('P')
    psun = rows[prac]
    for name in sys.argv[1:] or ['son15', 'cross3']:
        pred = np.full(len(rows), np.nan)
        for rt in psun.route_id.unique():
            h = prac & rows.route_id.eq(rt)
            l = pd.concat([learn, psun[psun.route_id.ne(rt)]], ignore_index=True)
            pred[h.to_numpy()] = CONFIGS[name](l, rows[h].reset_index(drop=True))
        l = pd.concat([learn, psun], ignore_index=True)
        pred[~prac.to_numpy()] = CONFIGS[name](l, rows[~prac].reset_index(drop=True))
        assert np.isfinite(pred).all()
        np.save(OUT / f'sun_sa_{name}.npy', pred)
        print(name, 'done', flush=True)
