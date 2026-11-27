"""SON26 일요일 후보: 종류가 다른 1단계로 base 더 만들기(연습 일요일, 노선 하나씩 빼고 보정).
  et_seq    ExtraTrees(로그 정답) + 차량 순서 피처          base = min(et_seq, 순서 CatBoost)
  log_seq   LightGBM L1(로그 정답) + 차량 순서 피처(차량 ID 없음)  base = min(log_seq, 순서 CatBoost)
  cat6_seq  CatBoost 깊이 6·2,000트리 + 차량 순서 피처     base = min(s_seq_noveh, cat6_seq)
SON25 일요일(다섯 base 1/5씩, 26.827)과 섞어 봄. 1단계 예측은 preds/sun_raw26.pkl.
실행: python experiments/son26/son26_bases.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))
sys.path.insert(0, str(HERE))
from catboost import CatBoostRegressor  # noqa: E402
from common import as_category, catboost_features, make_lgbm  # noqa: E402
from son11 import read_frames  # noqa: E402
from son17_grid import feats  # noqa: E402
from son19_sunday import inputs  # noqa: E402
from son21_sunday import predict, score  # noqa: E402
from son22_block import vehicle_features  # noqa: E402
from son22_grid import seq_raw  # noqa: E402
from son24_bases import W, corrected  # noqa: E402

RAW = HERE / 'preds' / 'sun_raw26.pkl'


def xs(learn, f):
    return feats(learn, f).join(seq_raw(f))


def et_seq(learn, rows):
    from sklearn.ensemble import ExtraTreesRegressor
    a, b = as_category(xs(learn, learn), xs(learn, rows))
    for c in a.columns:
        if str(a[c].dtype) == 'category':
            a[c], b[c] = a[c].cat.codes, b[c].cat.codes
    a, b = a.fillna(-1), b.fillna(-1)
    m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=.5, n_jobs=16, random_state=0)
    return np.expm1(m.fit(a, np.log1p(learn.tt_sec)).predict(b))


def log_seq(learn, rows):
    a, b = as_category(xs(learn, learn), xs(learn, rows))
    m = make_lgbm(min_child_samples=5, random_state=2)
    return np.expm1(m.fit(a, np.log1p(learn.tt_sec)).predict(b))


def cat6_seq(learn, rows):
    m = CatBoostRegressor(loss_function='MAE', iterations=2000, depth=6, learning_rate=.08, random_seed=1,
                          thread_count=8, verbose=False, allow_writing_files=False,
                          cat_features=['route_id', 'segment_id', 'vehicle_id'])
    m.fit(catboost_features(learn).join(seq_raw(learn)), learn.tt_sec)
    return m.predict(catboost_features(rows).join(seq_raw(rows)))


MODELS = {'et_seq': et_seq, 'log_seq': log_seq, 'cat6_seq': cat6_seq}


def raw(p_train, rows):
    r = pickle.loads(RAW.read_bytes()) if RAW.exists() else {}
    for k, fn in MODELS.items():
        if k not in r:
            r[k] = fn(p_train, rows)
            RAW.write_bytes(pickle.dumps(r))
            print(k, 'done', flush=True)
    return r


if __name__ == '__main__':
    root = HERE.parents[1]
    p_train, p_test = read_frames(root / 'data' / 'practice', True)
    s0, x0 = inputs()
    rows = s0.drop(columns='tt_sec')
    y = s0.tt_sec.to_numpy()
    R = raw(p_train, rows)
    old = pickle.loads((HERE.parent / 'son24' / 'preds' / 'sun_raw.pkl').read_bytes())
    for k, v in {**R, **old}.items():
        print(k, '혼자', round(float(np.abs(v - y).mean()), 3), flush=True)
    # SON25 일요일 재현
    s1, x1 = pickle.loads((HERE.parent / 'son22' / 'preds' / 'sunday_seqbase.pkl').read_bytes())
    s2, x2 = pickle.loads((HERE.parent / 'son24' / 'preds' / 'sunday_seqcat.pkl').read_bytes())
    C0 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_지.npy'); C1 = np.load(HERE.parent / 'son22' / 'preds' / 'sun_C_새.npy')
    C2 = np.load(HERE.parent / 'son24' / 'preds' / 'sun_C_seqcat.npy')
    vf = lambda x: x.join(vehicle_features(rows, x.base.to_numpy()))
    ps = [predict(vf(x0), C0, W), predict(vf(x1), C1, W), predict(vf(x2), C2, W),
          np.load(HERE.parent / 'son24' / 'preds' / 'sun_p_mean.npy'), np.load(HERE.parent / 'son24' / 'preds' / 'sun_p_veh.npy')]
    son25 = np.mean(ps, axis=0)
    m0, r0 = score(s0, np.round(son25, 1))
    print('SON25 재현', round(m0, 3), r0, flush=True)
    new = {}
    for k in MODELS:
        s1_, cat_ = (old['noveh'], R[k]) if k == 'cat6_seq' else (R[k], old['cat'])
        path = HERE / 'preds' / f'sun_p_{k}.npy'
        if path.exists():
            new[k] = np.load(path)
        else:
            new[k] = corrected(p_train, s0, s1_, cat_, np.minimum(s1_, cat_))
            np.save(path, new[k])
        print(k, '보정 혼자', *score(s0, new[k]), flush=True)
    for name, p in [(k, .8 * son25 + .2 * v) for k, v in new.items()] + \
                   [('SON25 0.625 + 셋 1/8씩', .625 * son25 + .125 * sum(new.values())),
                    ('여덟 1/8씩', (sum(ps) + sum(new.values())) / 8)]:
        m, r = score(s0, np.round(p, 1))
        print(f'{name:22s}', round(m, 3), r, f'개선 {sum(r[k] < r0[k] for k in r)}/4', flush=True)
