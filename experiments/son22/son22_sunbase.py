"""SON22 일요일 후보: 1단계(base)의 SON1 부분을 차량 순서 피처 모델(son22_grid s_seq_noveh)로 바꾸기.
base = min(1단계, CatBoost)는 그대로. 보정은 SON22와 같음(COLS + VEH, 섞기 0.375/0.5/0.125, 90%).
실행: python experiments/son22/son22_sunbase.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son17', 'son18', 'son19', 'son21', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))
sys.path.insert(0, str(HERE))
import son12  # noqa: E402
from son11 import read_frames  # noqa: E402
from son18_sunday import name_features  # noqa: E402
from son19_sunday import COLS, inputs  # noqa: E402
from son21_sunday import predict, score  # noqa: E402
from son22_block import VEH, run, vehicle_features  # noqa: E402
from son22_grid import NEW  # noqa: E402

CACHE = HERE / 'preds' / 'sunday_seqbase.pkl'


def seq_inputs(blend=None):
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    root = HERE.parents[1]
    p_train, p_test = read_frames(root / 'data' / 'practice', True)
    son12.predict_son1 = lambda t, r: NEW['s_seq_noveh'](t, r)
    original = son12.make_features
    son12.make_features = lambda t, r, b, s, c: original(t, r, b, s, c).join(name_features(r))
    sunday, x = son12.practice_inputs(p_train, p_test)
    son12.make_features = original
    CACHE.write_bytes(pickle.dumps((sunday, x)))
    return sunday, x


if __name__ == '__main__':
    s0, x0 = inputs()
    s1, x1 = seq_inputs()
    y = s0.tt_sec.to_numpy()
    for n, x in (('지금 base', x0), ('새 base', x1)):
        print(n, 'base MAE', round(float(np.abs(x.base - y).mean()), 3), flush=True)
    for n, (s, x) in (('지금 base', (s0, x0)), ('새 base', (s1, x1))):
        x = x.join(vehicle_features(s.drop(columns='tt_sec'), x.base.to_numpy()))
        C = run(s, x, COLS + VEH)
        m, r = score(s, predict(x, C, [.375, .5, .125]))
        print(n, '보정 후', round(m, 3), r, flush=True)
        np.save(HERE / 'preds' / f'sun_C_{n[0]}.npy', C)
