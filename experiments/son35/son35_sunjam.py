"""SON35 후보: 일요일 2회차에 그날 혼잡 지수(../son29/son29_dayjam.py) 추가. 평일 메타에서 대회 −0.008.
1회차 보정 예측으로 같은 날·노선·방향·시(+정류장 구간대, 노선·날, 노선·시) 꽉 찬 1시간 비율 평균을 계산(정답 안 씀).
옛 base 하나로 확인. 기준: SON28 2회차 27.071. 실행: python experiments/son35/son35_sunjam.py [old ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son28'), str(HERE.parent / 'son29'), str(HERE.parent / 'son22')]
import son28_sunround2 as s28  # noqa: E402
from son29_dayjam import dayjam  # noqa: E402

J = ['jam_rdh', 'jam_rdh_n', 'jam_rdhs', 'jam_rdhs_n', 'jam_rd', 'jam_rd_n', 'jam_rh', 'jam_rh_n', 'jam_self']
_r2 = s28.r2


def r2jam(rows, x, p1):
    r = _r2(rows, x, p1)
    j = dayjam(rows, p1)[J].add_suffix('_r1'); j.index = x.index
    return r.join(j)


if __name__ == '__main__':
    sunday, xs = s28.all_bases()
    s28.r2 = r2jam
    s28.R2 = s28.R2 + [c + '_r1' for c in J]
    (HERE / 'preds').mkdir(exist_ok=True)
    for k in sys.argv[1:] or ['old']:
        p1, p2 = s28.round2(sunday, xs[k], s28.COLS + s28.VEH)
        np.save(HERE / 'preds' / f'sunjam_{k}.npy', np.stack([p1, p2]))
        print(k, '1회차', *s28.score(sunday, p1)); print(k, '2회차 + 혼잡', *s28.score(sunday, p2), flush=True)
