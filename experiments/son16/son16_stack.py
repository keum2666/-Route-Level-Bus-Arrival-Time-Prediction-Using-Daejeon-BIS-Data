"""SON16 목·금 스태킹 검증: SON15의 33개 + son16_grid 새 후보. 메타 설정과 검증 방식은 son15_stack과 같음
(대회 fold 평가 땐 남은 대회 이틀 + 연습 목·금으로 메타 학습, 연습 목·금 평가 땐 대회 사흘로).
실행: python experiments/son16/son16_stack.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE)]
from son15_basepreds import BASE, OUT as OUT15  # noqa: E402
from son15_grid import MEMBERS, folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402

OUT16 = HERE / 'preds'
CONTEST = ['mon', 'tue', 'wed']


def load(name, k):
    p = OUT16 / f'{name}_{k}.npy'
    return np.load(p if p.exists() else OUT15 / f'{name}_{k}.npy')


ADDED = ['trip', 'plain', 'cat3', 'lgb1', 'xgb1']
NAMES = BASE + ADDED


def meta_x(names, k, dev=True, get=None):
    """메타 입력. dev=True면 각 예측을 '14개 평균과의 차이'로 넣음(SON16, 대회 평일 22.888 → 22.864)."""
    get = get or (lambda n: load(n, k))
    X = pd.DataFrame({n: get(n) for n in names})
    X['avg18'] = np.mean([get(m) for m in MEMBERS], axis=0)
    X['spread'] = X[list(names)].std(axis=1)
    if dev:
        for n in names:
            X[n] = X[n] - X.avg18
    return X


def evaluate(names, vals, seeds=3, with_prac=True, dev=True, **kw):
    cache = {k: (meta_x(names, k, dev), vals[k][1].tt_sec.to_numpy()) for k in vals}
    out = {}
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if with_prac and test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = cache[test]
        add = np.mean([fit_meta(Xt, yt, s, **kw).predict(Xv) for s in range(seeds)], axis=0)
        out[test] = mae(np.clip(Xv.avg18 + add, 0, None), yv)
    out['contest'] = float(np.mean([out[k] for k in CONTEST]))
    return {k: round(v, 3) for k, v in out.items()}


if __name__ == '__main__':
    vals = folds()
    print('SON15 (33개)', evaluate(BASE, vals, dev=False), flush=True)
    print('+ 새 후보 5개', evaluate(NAMES, vals, dev=False), flush=True)
    print('SON16: + 편차 입력', evaluate(NAMES, vals), flush=True)
    for n in ADDED:
        print(f'SON15 + {n}', evaluate(BASE + [n], vals, dev=False), flush=True)
