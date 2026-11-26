"""SON21 일요일 후보: 보정 모델 종류 늘리기. 기준 = SON20 일요일(연습 일요일 노선 하나씩 빼고 27.184).
SON20 = 0.2 × SON10 배율(70%) + 0.4 × 로그 LightGBM(90%) + 0.4 × 초 CatBoost(90%, SON10 피처 11개).
새 보정(모두 배율로 바꿔 90% 적용, 회차 100%, 1,500m 초과는 보정 안 함):
  cat_sec_all  초 CatBoost, 입력 전부(정류장 이름 종류 포함)
  lgb_sec      초 LightGBM(L1), 입력 전부
  cat_log      로그 CatBoost(MAE), 입력 전부
  lgb_log2     로그 LightGBM, 잎 31·나무 600·mcs 100
fold 배율은 preds/sunday_new.npy에 저장.
실행: python experiments/son21/son21_sunday.py
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'son19'))
from son19_sunday import COLS, inputs  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

OUT = HERE / 'preds'
NEW = ['cat_sec_all', 'lgb_sec', 'cat_log', 'lgb_log2']


def new_factors(xl, y, xh):
    tb, hb = xl.base.clip(lower=5), xh.base.clip(lower=5)
    dlog = np.log1p(y) - np.log1p(tb)
    out = []
    m = CatBoostRegressor(iterations=450, depth=5, learning_rate=0.035, loss_function='MAE', thread_count=8,
                          random_seed=0, verbose=False, allow_writing_files=False)
    out.append(1 + m.fit(xl[COLS], y - xl.base).predict(xh[COLS]) / hb)
    m = LGBMRegressor(objective='regression_l1', learning_rate=0.03, n_estimators=350, num_leaves=13,
                      min_child_samples=220, verbosity=-1, n_jobs=8, random_state=0)
    out.append(1 + m.fit(xl[COLS], y - xl.base).predict(xh[COLS]) / hb)
    m = CatBoostRegressor(iterations=450, depth=5, learning_rate=0.035, loss_function='MAE', thread_count=8,
                          random_seed=0, verbose=False, allow_writing_files=False)
    out.append(np.expm1(m.fit(xl[COLS], dlog, sample_weight=np.sqrt(tb)).predict(xh[COLS]) + np.log1p(hb)) / hb)
    m = LGBMRegressor(objective='regression_l1', learning_rate=0.03, n_estimators=600, num_leaves=31,
                      min_child_samples=100, verbosity=-1, n_jobs=8, random_state=0)
    out.append(np.expm1(m.fit(xl[COLS], dlog, sample_weight=np.sqrt(tb)).predict(xh[COLS]) + np.log1p(hb)) / hb)
    return np.column_stack([np.clip(np.asarray(f), 0.3, 3.0) for f in out])


def loro_new(sunday, x):
    path = OUT / 'sunday_new.npy'
    if path.exists():
        return np.load(path)
    G = np.zeros((len(sunday), len(NEW)))
    for route in sorted(sunday.route_nm.unique()):
        hold = sunday.route_nm.eq(route).to_numpy()
        G[hold] = new_factors(x.loc[~hold], sunday.tt_sec[~hold], x.loc[hold])
    OUT.mkdir(exist_ok=True)
    np.save(path, G)
    return G


def components(x, F, G):
    """열: son10(70%), lgb_log, cat_sec, + NEW 4개. 모두 초 단위 예측."""
    base = x.base.to_numpy(); lay = x.layover.to_numpy()
    s = lambda st: np.where(lay, 1.0, st)
    cols = [base * (1 + s(.7) * (F[:, 0] - 1)), base * (1 + s(.9) * (F[:, 1] - 1)), base * (1 + s(.9) * (F[:, 2] - 1))]
    cols += [base * (1 + s(.9) * (G[:, j] - 1)) for j in range(G.shape[1])]
    return np.column_stack(cols)


def predict(x, C, w):
    long_ = x.dist_m.to_numpy() > 1500
    base = x.base.to_numpy()
    w = np.asarray(w, dtype=float) / np.sum(w)
    return np.clip(np.where(long_, base, C @ w), 0, None).round(1)


def score(sunday, p):
    e = np.abs(p - sunday.tt_sec.to_numpy())
    return e.mean(), pd.Series(e).groupby(sunday.route_nm.to_numpy()).mean().round(3).to_dict()


if __name__ == '__main__':
    sunday, x = inputs()
    F = np.load(HERE.parent / 'son19' / 'preds' / 'sunday_F.npy')
    G = loro_new(sunday, x)
    C = components(x, F, G)
    names = ['son10', 'lgb_log', 'cat_sec'] + NEW
    ref = [.2, .4, .4, 0, 0, 0, 0]
    m0, r0 = score(sunday, predict(x, C, ref))
    print('SON20 재현', round(m0, 3), r0, flush=True)
    for j, n in enumerate(names):
        w = np.zeros(len(names)); w[j] = 1
        print(f'{n} 혼자', *[round(v, 3) if isinstance(v, float) else v for v in score(sunday, predict(x, C, w))], flush=True)
    for j in range(3, len(names)):
        for a in (.2, .4):
            w = np.array(ref) * (1 - a); w[j] = a
            m, r = score(sunday, predict(x, C, w))
            better = sum(r[k] < r0[k] for k in r)
            print(f'SON20 × {1 - a:.1f} + {names[j]} {a}', round(m, 3), r, f'개선 노선 {better}/4', flush=True)
    # 작은 격자: son10, lgb_log, cat_sec, 새 것 넷 중 0/0.1/0.2 조합(합이 1이 되게 정규화)
    best = []
    for w in product((0, .1, .2), (.2, .3, .4), (.2, .3, .4), (0, .1, .2), (0, .1, .2), (0, .1, .2), (0, .1, .2)):
        m, r = score(sunday, predict(x, C, w))
        best.append((m, w, r))
    best.sort(key=lambda t: t[0])
    for m, w, r in best[:8]:
        print('격자', round(m, 3), np.round(np.asarray(w) / sum(w), 3).tolist(), r, flush=True)
