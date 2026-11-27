"""SON24 일요일 후보 2: base 종류 늘리기. 1단계 예측(연습 일요일)을 preds/sun_raw.pkl에 저장해 다시 씀.
  b_mean    mean(s_seq_noveh, 순서 CatBoost)
  b_veh     min(s_seq(차량 ID 포함), 순서 CatBoost)
보정은 SON22와 같음. SON24(옛·s_seq_noveh·둘 다 순서 base 1/3씩, 26.879)와 섞어 봄.
실행: python experiments/son24/son24_bases.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son17', 'son18', 'son19', 'son21', 'son22', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))
sys.path.insert(0, str(HERE))
import son12  # noqa: E402
from son11 import read_frames  # noqa: E402
from son18_sunday import name_features  # noqa: E402
from son19_sunday import COLS, inputs  # noqa: E402
from son21_sunday import predict, score  # noqa: E402
from son22_block import VEH, run, vehicle_features  # noqa: E402
from son22_grid import NEW  # noqa: E402
from son24_sunbase import cat_seq  # noqa: E402

RAW = HERE / 'preds' / 'sun_raw.pkl'
W = [.375, .5, .125]


def raw(p_train, rows):
    if RAW.exists():
        return pickle.loads(RAW.read_bytes())
    r = {'noveh': NEW['s_seq_noveh'](p_train, rows), 'veh': NEW['s_seq'](p_train, rows), 'cat': cat_seq(p_train, rows)}
    RAW.write_bytes(pickle.dumps(r))
    return r


def corrected(p_train, sunday, son1, cat, base):
    rows = sunday.drop(columns='tt_sec')
    idx = sunday.index
    son1, cat, base = (pd.Series(np.asarray(v), index=idx) for v in (son1, cat, base))
    x = son12.make_features(p_train, rows, base, son1, cat).join(name_features(rows))
    x = x.join(vehicle_features(rows, x.base.to_numpy()))
    C = run(sunday, x, COLS + VEH)
    return predict(x, C, W)


if __name__ == '__main__':
    root = HERE.parents[1]
    p_train, p_test = read_frames(root / 'data' / 'practice', True)
    s0, x0 = inputs()
    rows = s0.drop(columns='tt_sec')
    R = raw(p_train, rows)
    y = s0.tt_sec.to_numpy()
    for k, v in R.items():
        print(k, '혼자', round(float(np.abs(v - y).mean()), 3), flush=True)
    # SON24 재현용 세 예측
    s1, x1 = pickle.loads((HERE.parent / 'son22' / 'preds' / 'sunday_seqbase.pkl').read_bytes())
    s2, x2 = pickle.loads((HERE / 'preds' / 'sunday_seqcat.pkl').read_bytes())
    C0 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_지.npy'); C1 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_새.npy')
    C2 = np.load(HERE / 'preds' / 'sun_C_seqcat.npy')
    xv0 = x0.join(vehicle_features(rows, x0.base.to_numpy()))
    xv1 = x1.join(vehicle_features(rows, x1.base.to_numpy()))
    xv2 = x2.join(vehicle_features(rows, x2.base.to_numpy()))
    p0, p1, p2 = predict(xv0, C0, W), predict(xv1, C1, W), predict(xv2, C2, W)
    son24 = (p0 + p1 + p2) / 3
    print('SON24 재현', *score(s0, np.round(son24, 1)), flush=True)
    pm = corrected(p_train, s0, R['noveh'], R['cat'], (R['noveh'] + R['cat']) / 2)
    np.save(HERE / 'preds' / 'sun_p_mean.npy', pm)
    print('b_mean 혼자', *score(s0, pm), flush=True)
    pv = corrected(p_train, s0, R['veh'], R['cat'], np.minimum(R['veh'], R['cat']))
    np.save(HERE / 'preds' / 'sun_p_veh.npy', pv)
    print('b_veh 혼자', *score(s0, pv), flush=True)
    for name, p in [('SON24 3/4 + b_mean 1/4', .75 * son24 + .25 * pm), ('SON24 3/4 + b_veh 1/4', .75 * son24 + .25 * pv),
                    ('다섯 1/5씩', (p0 + p1 + p2 + pm + pv) / 5), ('SON24 0.6 + 둘 0.2씩', .6 * son24 + .2 * pm + .2 * pv),
                    ('SON24 0.5 + 둘 0.25씩', .5 * son24 + .25 * pm + .25 * pv)]:
        print(f'{name:24s}', *score(s0, np.round(p, 1)), flush=True)
