"""SON28 후보: 일요일 보정 2회차. 1회차 보정 예측으로 차량 하루 피처(vd_ratio)를 다시 계산하고 1회차/base 비를 더해 보정을 한 번 더.
누수 방지(중첩): 검증 노선 R의 2회차 학습 노선 피처는 R을 뺀 세 노선끼리 노선 하나씩 빼기로 만든 1회차 예측.
먼저 base 하나(옛 base)로 확인. 실행: python experiments/son28/son28_sunround2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24', ''):
    sys.path.insert(0, str(E / p) if p else str(E))
import son21_sunday  # noqa: E402
from son19_sunday import COLS, factors, inputs  # noqa: E402
from son21_sunday import new_factors, predict, score  # noqa: E402
from son22_block import VEH, run, vehicle_features  # noqa: E402
from son24_bases import W  # noqa: E402

R2 = ['vd_ratio_r1', 'r1_ratio', 'vd_r1_mean']


def r2(rows, x, p1):
    v = vehicle_features(rows, p1)
    r = pd.DataFrame(index=x.index)
    r['vd_ratio_r1'] = v.vd_ratio
    r['r1_ratio'] = np.asarray(p1) / x.base.clip(lower=5).to_numpy()
    vd = rows.vehicle_id.astype(str) + '|' + rows.date.astype(str) + '|' + rows.arrive_hour.astype(str)
    r['vd_r1_mean'] = r.r1_ratio.groupby(vd).transform('mean')
    return r


def correct(xl, yl, xh, cols):
    son21_sunday.COLS = cols
    F = np.column_stack(factors(xl, yl, xh, cols)); G = new_factors(xl, yl, xh)[:, :1]
    son21_sunday.COLS = COLS
    base = xh.base.to_numpy(); s = np.where(xh.layover.to_numpy(), 1.0, .9)
    C = np.column_stack([base * (1 + s * (F[:, 1] - 1)), base * (1 + s * (F[:, 2] - 1)), base * (1 + s * (G[:, 0] - 1))])
    return predict(xh, C, W)


def round2(sunday, x, cols):
    rows = sunday.drop(columns='tt_sec'); y = sunday.tt_sec
    p1 = predict(x, run(sunday, x, cols), W)
    p2 = np.zeros(len(x))
    for R in sorted(sunday.route_nm.unique()):
        h = sunday.route_nm.eq(R).to_numpy()
        inner = predict(x.loc[~h], run(sunday.loc[~h], x.loc[~h], cols), W)
        xl = x.loc[~h].join(r2(rows.loc[~h], x.loc[~h], inner))
        xh = x.loc[h].join(r2(rows.loc[h], x.loc[h], p1[h]))
        p2[h] = correct(xl, y[~h], xh, cols + R2)
    return p1, p2


def all_bases():
    """SON25 일요일의 다섯 base 입력 x."""
    import pickle
    import son12
    from son11 import read_frames
    from son18_sunday import name_features
    s0, x0 = inputs()
    rows = s0.drop(columns='tt_sec')
    _, x1 = pickle.loads((E / 'son22' / 'preds' / 'sunday_seqbase.pkl').read_bytes())
    _, x2 = pickle.loads((E / 'son24' / 'preds' / 'sunday_seqcat.pkl').read_bytes())
    R = pickle.loads((E / 'son24' / 'preds' / 'sun_raw.pkl').read_bytes())
    p_train, _ = read_frames(E.parent / 'data' / 'practice', True)
    xs = {'old': x0, 'seq': x1, 'seqcat': x2}
    for name, son1, base in (('mean', R['noveh'], (R['noveh'] + R['cat']) / 2), ('veh', R['veh'], np.minimum(R['veh'], R['cat']))):
        sr = lambda v: pd.Series(np.asarray(v), index=s0.index)
        xs[name] = son12.make_features(p_train, rows, sr(base), sr(son1), sr(R['cat'])).join(name_features(rows))
    return s0, {k: v.join(vehicle_features(rows, v.base.to_numpy())) for k, v in xs.items()}


if __name__ == '__main__':
    sunday, xs = all_bases()
    cols = COLS + VEH
    (HERE / 'preds').mkdir(exist_ok=True)
    P1, P2 = [], []
    for k, x in xs.items():
        f = HERE / 'preds' / f'sun_r12_{k}.npy'
        if f.exists():
            p1, p2 = np.load(f)
        else:
            p1, p2 = round2(sunday, x, cols); np.save(f, np.stack([p1, p2]))
        P1.append(p1); P2.append(p2)
        print(k, '1회차', *score(sunday, p1), '| 2회차', *score(sunday, p2), flush=True)
    a, b = np.mean(P1, axis=0), np.mean(P2, axis=0)
    print('다섯 1회차(SON25)', *score(sunday, np.round(a, 1)))
    for w in (.25, .5, .75, 1):
        print(f'다섯 2회차 {w}', *score(sunday, np.round((1 - w) * a + w * b, 1)))
