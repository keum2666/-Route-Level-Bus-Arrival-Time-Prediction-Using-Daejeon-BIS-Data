"""SON29 후보: 일요일 2회차 피처 늘리기(옛 base 하나로 확인). SON28 R2 3개 + 1회차 예측으로 계산한 시 블록 피처
(block2: 블록 안 누적·나머지 합·3600 − 나머지·앞뒤 행 비). 기준: 옛 base 1회차 27.112, SON28 2회차 27.071.
실행: python experiments/son29/son29_sunr2more.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son28'), str(HERE.parent / 'son22')]
import son28_sunround2 as s28  # noqa: E402
from son22_stack2 import block2  # noqa: E402

B = ['vb_cum_before', 'vb_cum_after', 'vb_other', 'vb_fill', 'nb_prev', 'nb_next']


_r2 = s28.r2


def r2more(rows, x, p1):
    r = _r2(rows, x, p1)
    b = block2(rows, p1)[B].add_suffix('_r1'); b.index = x.index
    b['vb_fill_ratio_r1'] = b.vb_fill_r1 / np.clip(np.asarray(p1), 5, None)
    return r.join(b)


if __name__ == '__main__':
    sunday, xs = s28.all_bases()
    x = xs['old']
    s28.r2 = r2more
    s28.R2 = s28.R2 + [c + '_r1' for c in B] + ['vb_fill_ratio_r1']
    p1, p2 = s28.round2(sunday, x, s28.COLS + s28.VEH)
    print('1회차', *s28.score(sunday, p1)); print('2회차 + 블록', *s28.score(sunday, p2))
