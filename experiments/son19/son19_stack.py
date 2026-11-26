"""SON19 목·금 스태킹 검증. 기준 = SON18(51개 편차 + 시 경계 블록, 대회 평일 22.762).
1) son19_grid 새 후보를 하나씩·전부 더하기
2) 메타 입력에 행 문맥 피처 더하기(시간·구간·운행 위치). 노선 ID는 대회·연습이 달라 안 넣음.
실행: python experiments/son19/son19_stack.py [후보 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son16'), str(HERE.parent / 'son17'), str(HERE.parent / 'son18'), str(HERE)]
import son16_stack  # noqa: E402
import son18_stack  # noqa: E402,F401  (load 패치: son18 → son17 → son16 예측)
from son14_features import add_trips  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST, meta_x  # noqa: E402
from son18_block import NAMES as NAMES18, block_features  # noqa: E402

OUT19 = HERE / 'preds'
_load18 = son16_stack.load


def load(name, k):
    p = OUT19 / f'{name}_{k}.npy'
    return np.load(p) if p.exists() else _load18(name, k)


son16_stack.load = load

CANDIDATES = ['g_trip', 'g_vehday', 'g_headway', 'g_combo', 'g_place', 'g_all', 'rdir_veh', 'rdir_place']


def context(rows, avg, which):
    d = add_trips(rows.reset_index(drop=True))
    r = pd.DataFrame(index=d.index)
    if 'time' in which:
        r['c_hour'] = d.arrive_hour
        r['c_dir'] = d.direction.astype(float)
    if 'seg' in which:
        mx = d.groupby(['route_id', 'direction']).stop_seq.transform('max')
        r['c_dist'] = d.dist_m
        r['c_seqfrac'] = d.stop_seq / mx
        r['c_pace'] = np.asarray(avg) / d.dist_m.clip(lower=30)
    if 'trip' in which:
        g = d.groupby('trip')
        r['c_tpos'] = g.cumcount()
        r['c_tleft'] = g.trip.transform('size') - r.c_tpos - 1
    return r


def build(names, vals, ctx=()):
    cache = {}
    for k in vals:
        rows = vals[k][1]
        X = meta_x(names, k).reset_index(drop=True)
        parts = [X, block_features(rows, X.avg18.to_numpy()).reset_index(drop=True)]
        if ctx:
            parts.append(context(rows, X.avg18.to_numpy(), ctx))
        cache[k] = (pd.concat(parts, axis=1), rows.tt_sec.to_numpy())
    return cache


def evaluate(names, vals, ctx=(), seeds=3, **kw):
    cache = build(names, vals, ctx)
    out = {}
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = cache[test]
        add = np.mean([fit_meta(Xt, yt, s, **kw).predict(Xv) for s in range(seeds)], axis=0)
        out[test] = mae(np.clip(Xv.avg18 + add, 0, None), yv)
    out['contest'] = float(np.mean([out[k] for k in CONTEST]))
    return {k: round(v, 3) for k, v in out.items()}


if __name__ == '__main__':
    vals = folds()
    mode = sys.argv[1] if len(sys.argv) > 1 else 'models'
    if mode == 'ctx':
        print('SON18', evaluate(NAMES18, vals), flush=True)
        for c in (['time'], ['seg'], ['trip'], ['time', 'seg', 'trip']):
            print('+ 문맥', '+'.join(c), evaluate(NAMES18, vals, c), flush=True)
    else:
        cands = sys.argv[2:] or [c for c in CANDIDATES if (OUT19 / f'{c}_prac.npy').exists()]
        print('SON18', evaluate(NAMES18, vals), flush=True)
        for c in cands:
            print(f'SON18 + {c}', evaluate(NAMES18 + [c], vals), flush=True)
        print('SON18 + 전부', evaluate(NAMES18 + cands, vals), flush=True)
