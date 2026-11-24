"""시 경계 부등식 확인. 같은 운행에서 시 h에 든 행 j..k(앞 행 j-1은 h-1, 뒤 행 k+1은 h+1, 정류장 빠짐 없음)이면
  안쪽 합  tt_j + ... + tt_(k-1)      < 3600   (t_k - t_j, 둘 다 h시 안)
  바깥 합  tt_(j-1) + ... + tt_k      > 3600   (t_(k+1) - t_(j-1), h-1시에서 h+1시)
정답으로 성립하는지, SON18 예측이 얼마나 어기는지 봄.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son16'), str(HERE)]
from son14_features import add_trips  # noqa: E402
from son16_grid import folds  # noqa: E402
from son18 import MEMBERS  # noqa: E402

PRED = HERE.parent / 'son16' / 'preds'


def blocks(f):
    """(행 위치 배열 j-1..k, 시) 목록. 위치는 f 안 순서."""
    d = add_trips(f.reset_index(drop=True))
    pos = d.index.to_numpy(); trip = d.trip.to_numpy(); h = d.arrive_hour.to_numpy(); s = d.stop_seq.to_numpy()
    out = []
    i, n = 0, len(d)
    while i < n:
        j = i
        while j + 1 < n and trip[j + 1] == trip[i]:
            j += 1
        # 운행 i..j
        a = i
        while a <= j:
            b = a
            while b + 1 <= j and h[b + 1] == h[a]:
                b += 1
            if a - 1 >= i and b + 1 <= j and h[a - 1] == h[a] - 1 and h[b + 1] == h[a] + 1 \
                    and np.all(np.diff(s[a - 1:b + 2]) == 1):
                out.append(pos[a - 1:b + 1])
            a = b + 1
        i = j + 1
    return out


if __name__ == '__main__':
    vals = folds()
    for k, (l, r) in vals.items():
        p = np.mean([np.load(PRED / f'{m}_{k}.npy') for m in MEMBERS], axis=0)
        y = r.tt_sec.to_numpy()
        bl = blocks(r)
        inner_t = np.array([y[b[1:-1]].sum() for b in bl]); outer_t = np.array([y[b].sum() for b in bl])
        inner_p = np.array([p[b[1:-1]].sum() for b in bl]); outer_p = np.array([p[b].sum() for b in bl])
        rows = np.unique(np.concatenate(bl))
        print(k, f'블록 {len(bl)}, 덮는 행 {len(rows)}/{len(r)}',
              f'정답 위반 안 {np.mean(inner_t >= 3600):.3f} 밖 {np.mean(outer_t <= 3600):.3f}',
              f'예측 위반 안 {np.mean(inner_p >= 3600):.3f} 밖 {np.mean(outer_p <= 3600):.3f}',
              f'예측 바깥합-3600 중앙값 {np.median(outer_p - 3600):.0f} 정답 {np.median(outer_t - 3600):.0f}', flush=True)
