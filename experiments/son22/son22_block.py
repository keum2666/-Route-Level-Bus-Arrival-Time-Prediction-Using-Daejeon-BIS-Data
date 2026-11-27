"""SON22 일요일 후보: 보정 모델 입력에 시 경계 블록 피처(운행 단위, SON18 목·금에서 효과) + 차량 하루 단위 피처 추가.
회차 구간(행 1.4%, 일요일 오차의 10%)이 쉼/안 쉼으로 갈리는데, 같은 시에 그 차량이 몇 행을 달렸는지가 단서가 될 수 있음.
기준 = SON21 일요일 27.151. 실행: python experiments/son22/son22_block.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))
from son18_block import block_features  # noqa: E402
from son19_sunday import COLS, factors, inputs  # noqa: E402
from son21_sunday import new_factors, predict, score  # noqa: E402

BLK = ['blk_ratio', 'blk_n', 'blk_slack', 'blk_gap']
VEH = ['vd_n', 'vd_ratio', 'vd_next_gap', 'vd_prev_gap', 'vd_first', 'vd_last']


def vehicle_features(rows, pred):
    d = rows.assign(_p=np.asarray(pred, dtype=float))
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    r = pd.DataFrame(index=d.index)
    r['vd_n'] = d.groupby(key)._p.transform('size')
    r['vd_ratio'] = 3600 / d.groupby(key)._p.transform('sum').clip(lower=60)
    same_n, same_p = vd.eq(vd.shift(-1)), vd.eq(vd.shift())
    r['vd_next_gap'] = (d.arrive_hour.shift(-1) - d.arrive_hour).where(same_n)
    r['vd_prev_gap'] = (d.arrive_hour - d.arrive_hour.shift()).where(same_p)
    h = d.groupby(vd).arrive_hour
    r['vd_first'] = (d.arrive_hour - h.transform('min'))
    r['vd_last'] = (h.transform('max') - d.arrive_hour)
    return r


def add(sunday, x):
    rows = sunday.drop(columns='tt_sec')
    return x.join(block_features(rows, x.base.to_numpy())).join(vehicle_features(rows, x.base.to_numpy()))


def run(sunday, x, cols):
    y = sunday.tt_sec
    F = np.zeros((len(x), 3)); G = np.zeros((len(x), 1))
    import son21_sunday
    son21_sunday.COLS = cols
    for route in sorted(sunday.route_nm.unique()):
        h = sunday.route_nm.eq(route).to_numpy()
        F[h] = np.column_stack(factors(x.loc[~h], y[~h], x.loc[h], cols))
        G[h] = new_factors(x.loc[~h], y[~h], x.loc[h])[:, :1]
    son21_sunday.COLS = COLS
    base = x.base.to_numpy(); lay = x.layover.to_numpy()
    s = np.where(lay, 1.0, .9)
    C = np.column_stack([base * (1 + s * (F[:, 1] - 1)), base * (1 + s * (F[:, 2] - 1)), base * (1 + s * (G[:, 0] - 1))])
    return C


if __name__ == '__main__':
    sunday, x = inputs()
    x = add(sunday, x)
    lay = x.layover.to_numpy().astype(bool)
    print('블록 피처 있는 행', round(x.blk_ratio.notna().mean(), 3), flush=True)
    for name, cols in [('SON21 피처', COLS), ('+ 블록', COLS + BLK), ('+ 차량', COLS + VEH), ('+ 블록 + 차량', COLS + BLK + VEH)]:
        C = run(sunday, x, cols)
        p = predict(x, C, [.375, .5, .125])
        m, r = score(sunday, p)
        e = np.abs(p - sunday.tt_sec.to_numpy())
        print(f'{name:14s}', round(m, 3), r, '회차', round(e[lay].mean(), 1), '일반', round(e[~lay].mean(), 3), flush=True)
        np.save(HERE / "preds" / f"C_{len(cols)}.npy", C)
