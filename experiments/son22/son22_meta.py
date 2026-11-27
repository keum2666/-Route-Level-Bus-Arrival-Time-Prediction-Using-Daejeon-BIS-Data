"""SON22 일요일 후보: 보정 예측 7개를 고정 비율 대신 2단계 LightGBM으로 섞기(목·금 쌓기와 같은 생각).
기준 = SON21 일요일(연습 일요일 노선 하나씩 빼고 27.151).
실행: python experiments/son22/son22_meta.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'son19'))
sys.path.insert(0, str(HERE.parent / 'son21'))
from son19_sunday import COLS, inputs  # noqa: E402
from son21_sunday import components, predict, score  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

W21 = [0, .375, .5, .125, 0, 0, 0]


def meta_loro(sunday, x, C, ref, extra, params, target='ratio', seeds=(0, 1, 2)):
    y = sunday.tt_sec.to_numpy(); base = np.clip(x.base.to_numpy(), 5, None)
    R = C / base[:, None]
    feats = pd.DataFrame(R - 1, columns=[f'r{j}' for j in range(C.shape[1])], index=x.index)
    feats['ref_r'] = ref / base
    feats['spread'] = R.std(axis=1)
    feats = feats.join(x[extra])
    out = np.zeros(len(y))
    for route in sorted(sunday.route_nm.unique()):
        h = sunday.route_nm.eq(route).to_numpy()
        ps = []
        for s in seeds:
            m = LGBMRegressor(objective='regression_l1', verbosity=-1, n_jobs=8, random_state=s, **params)
            if target == 'ratio':
                m.fit(feats[~h], (y[~h] - ref[~h]) / base[~h], sample_weight=base[~h])
                ps.append(ref[h] + m.predict(feats[h]) * base[h])
            else:
                m.fit(feats[~h], y[~h] - ref[~h])
                ps.append(ref[h] + m.predict(feats[h]))
        out[h] = np.mean(ps, axis=0)
    long_ = x.dist_m.to_numpy() > 1500
    return np.clip(np.where(long_, ref, out), 0, None).round(1)


if __name__ == '__main__':
    sunday, x = inputs()
    F = np.load(HERE.parent / 'son19' / 'preds' / 'sunday_F.npy')
    G = np.load(HERE.parent / 'son21' / 'preds' / 'sunday_new.npy')
    C = components(x, F, G)
    ref = predict(x, C, W21)
    m0, r0 = score(sunday, ref)
    print('SON21 재현', round(m0, 3), r0, flush=True)
    small = ['base', 'dist_m', 'layover']
    small = [c for c in small if c in x.columns]
    hour = [c for c in x.columns if 'hour' in c][:2]
    for name, extra in [('보정만', small), ('보정+시간', small + hour), ('보정+전부', COLS)]:
        for lr, n, leaves, mcs in [(0.03, 200, 7, 400), (0.03, 400, 15, 200), (0.02, 300, 7, 800)]:
            for tgt in ('ratio', 'sec'):
                p = meta_loro(sunday, x, C, ref, extra, dict(learning_rate=lr, n_estimators=n, num_leaves=leaves,
                                                             min_child_samples=mcs, colsample_bytree=0.7), tgt)
                m, r = score(sunday, p)
                better = sum(r[k] < r0[k] for k in r)
                print(f'{name} lr{lr} n{n} l{leaves} mcs{mcs} {tgt}', round(m, 3), r, f'개선 {better}/4', flush=True)
