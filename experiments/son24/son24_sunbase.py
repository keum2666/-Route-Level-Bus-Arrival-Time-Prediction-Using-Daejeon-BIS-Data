"""SON24 일요일 후보: base = min(1단계, CatBoost)의 CatBoost 부분에도 차량 순서 피처(son22_grid.seq_raw) 추가.
1단계는 SON23 새 쪽과 같은 s_seq_noveh. 보정은 SON22·23과 같음(COLS + VEH, 0.375/0.5/0.125, 90%).
SON23 = 0.5 × 옛 base 보정 + 0.5 × s_seq_noveh base 보정(26.960). 여기에 세 번째(둘 다 순서 피처 base)를 섞어 봄.
실행: python experiments/son24/son24_sunbase.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son17', 'son18', 'son19', 'son21', 'son22', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))
import son12  # noqa: E402
from common import catboost_features, make_catboost  # noqa: E402
from son11 import read_frames  # noqa: E402
from son18_sunday import name_features  # noqa: E402
from son19_sunday import COLS, inputs  # noqa: E402
from son21_sunday import predict, score  # noqa: E402
from son22_block import VEH, run, vehicle_features  # noqa: E402
from son22_grid import NEW, seq_raw  # noqa: E402

CACHE = HERE / 'preds' / 'sunday_seqcat.pkl'


def cat_seq(learn, rows):
    m = make_catboost()
    m.fit(catboost_features(learn).join(seq_raw(learn)), learn.tt_sec)
    return m.predict(catboost_features(rows).join(seq_raw(rows)))


def seq_inputs():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    root = HERE.parents[1]
    p_train, p_test = read_frames(root / 'data' / 'practice', True)
    son12.predict_son1 = lambda t, r: NEW['s_seq_noveh'](t, r)
    son12.predict_catboost = cat_seq
    original = son12.make_features
    son12.make_features = lambda t, r, b, s, c: original(t, r, b, s, c).join(name_features(r))
    sunday, x = son12.practice_inputs(p_train, p_test)
    son12.make_features = original
    CACHE.write_bytes(pickle.dumps((sunday, x)))
    return sunday, x


if __name__ == '__main__':
    s0, x0 = inputs()
    s1, x1 = pickle.loads((HERE.parent / 'son22' / 'preds' / 'sunday_seqbase.pkl').read_bytes())
    s2, x2 = seq_inputs()
    y = s0.tt_sec.to_numpy()
    print('base MAE: 옛', round(float(np.abs(x0.base - y).mean()), 3), '| SON23 새', round(float(np.abs(x1.base - y).mean()), 3),
          '| 둘 다 순서', round(float(np.abs(x2.base - y).mean()), 3),
          '| CatBoost 옛', round(float(np.abs(x1.catboost - y).mean()), 3) if 'catboost' in x1 else '',
          '| CatBoost 순서', round(float(np.abs(x2.catboost - y).mean()), 3) if 'catboost' in x2 else '', flush=True)
    xx = x2.join(vehicle_features(s2.drop(columns='tt_sec'), x2.base.to_numpy()))
    C2 = run(s2, xx, COLS + VEH)
    np.save(HERE / 'preds' / 'sun_C_seqcat.npy', C2)
    C0 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_지.npy'); C1 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_새.npy')
    w = [.375, .5, .125]
    p0, p1, p2 = predict(x0, C0, w), predict(x1, C1, w), predict(xx, C2, w)
    for name, p in [('SON23', .5 * p0 + .5 * p1), ('둘 다 순서 base 혼자', p2),
                    ('1/3씩', (p0 + p1 + p2) / 3), ('0.25 / 0.25 / 0.5', .25 * p0 + .25 * p1 + .5 * p2),
                    ('0.5 옛 + 0.5 둘 다 순서', .5 * p0 + .5 * p2), ('0.2 / 0.4 / 0.4', .2 * p0 + .4 * p1 + .4 * p2)]:
        m, r = score(s0, np.round(p, 1))
        print(f'{name:24s}', round(m, 3), r, flush=True)
