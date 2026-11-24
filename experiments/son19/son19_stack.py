"""SON19 2단계 스태킹 검증. 1단계 = son16_grid 후보 28개의 날짜 fold 예측(experiments/son16/preds).
메타 모델 = LightGBM(L1)이 'SON18 평균에 더할 값'을 학습. 입력 = 28개 예측, 예측 흩어짐, 운행 위치, 시, 거리.
메타 학습은 대회 월·화·수 fold 중 평가일을 뺀 이틀(연습 fold 평가는 사흘 모두) → 날짜 단위로 정직함.
실행: python experiments/son19/son19_stack.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son16'), str(HERE.parent / 'son18'),
                str(HERE)]
from common import make_lgbm  # noqa: E402
from son14_features import trip_features  # noqa: E402
from son18 import MEMBERS  # noqa: E402
from son19_basepreds import BASE  # noqa: E402

FOLD_PRED = HERE.parent / 'son16' / 'preds'
CONTEST = ['mon', 'tue', 'wed']
META = dict(n_estimators=600, learning_rate=.03, num_leaves=31, min_child_samples=100)


def meta_frame(rows, load, names=BASE, context=False):
    """rows: 그 fold의 평가 행(원래 순서), load(name) -> 예측 배열."""
    X = pd.DataFrame({n: load(n) for n in names})
    X['avg18'] = np.mean([load(m) for m in MEMBERS], axis=0)
    X['spread'] = X[list(names)].std(axis=1)
    if context:
        tf = trip_features(rows).reset_index(drop=True)
        for c in ['th_kind', 'th_pos', 'th_from_end']:
            X[c] = tf[c].to_numpy()
        X['hour'] = rows.arrive_hour.to_numpy()
        X['dist'] = rows.dist_m.to_numpy()
    return X


def fit_meta(X, y, seed=0, **kw):
    return make_lgbm(**{**META, 'random_state': seed, **kw}).fit(X, y - X.avg18)


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


if __name__ == '__main__':
    from son16_grid import folds
    vals = folds()
    variants = {
        'SON18 평균': None,
        '28개 + 문맥': dict(),
        '28개만': dict(context=False),
        'SON18 14개 + 문맥': dict(names=MEMBERS),
        '28개 + 문맥, 시드 3개': dict(seeds=3),
        '28개 + 문맥, 잎 15': dict(kw=dict(num_leaves=15, min_child_samples=200, n_estimators=400)),
    }
    for vname, v in variants.items():
        out = {}
        cache = {}
        for k, (_, r) in vals.items():
            v_ = v or {}
            load = lambda n, k=k: np.load(FOLD_PRED / f'{n}_{k}.npy')
            cache[k] = (meta_frame(r, load, v_.get('names', BASE), v_.get('context', True)), r.tt_sec.to_numpy())
        for test in vals:
            Xv, yv = cache[test]
            if v is None:
                out[test] = mae(Xv.avg18, yv); continue
            tr = [k for k in CONTEST if k != test]
            Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
            ps = [fit_meta(Xt, yt, s, **v.get('kw', {})).predict(Xv) for s in range(v.get('seeds', 1))]
            out[test] = mae(Xv.avg18 + np.mean(ps, axis=0), yv)
        c = np.mean([out[k] for k in CONTEST])
        print(f'{vname}: 대회 평일 {c:.3f} / 연습 {out["prac"]:.3f}', {k: round(x, 3) for k, x in out.items()}, flush=True)
