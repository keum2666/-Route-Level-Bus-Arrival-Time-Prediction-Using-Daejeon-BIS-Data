"""SON16 일요일 2단계: 연습 일요일 정답으로 메타 LightGBM 학습(노선 하나씩 빼고 검증). 기준 = SON15 일요일(27.330).
입력: 1단계 예측(son16_sunday_base.py) + 흩어짐 + 기준 예측(ref) + 문맥(시·거리·배차간격 등). 정답 − ref를 학습.
실행: python experiments/son16/son16_sunday_stack.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE)]
from common import make_lgbm  # noqa: E402
from son16_sunday_base import OUT, SUN_BASE, sunday_frames  # noqa: E402

META = dict(n_estimators=400, learning_rate=.03, num_leaves=15, min_child_samples=200)
CONTEXT = ['arrive_hour', 'dist_m', 'interval_sun', 'interval_wd', 'stop_seq', 'route_type']


def available():
    return [n for n in SUN_BASE if (OUT / f'sun_{n}.npy').exists()]


def frame(names, context=True, ref=True):
    _, rows = sunday_frames()
    assert (np.load(OUT / 'sun_row_id.npy', allow_pickle=True) == rows.row_id.to_numpy()).all()
    X = pd.DataFrame({n: np.load(OUT / f'sun_{n}.npy') for n in names})
    X['spread'] = X[names].std(axis=1)
    r = pd.read_parquet(OUT / 'sun_ref.parquet').set_index('row_id').ref
    X['ref'] = r.reindex(rows.row_id).to_numpy()
    X['ratio'] = X.ref / X[names].mean(axis=1).clip(lower=5)
    if context:
        for c in CONTEXT:
            X[c] = rows[c].to_numpy()
    if not ref:
        X = X.drop(columns=['ratio'])
    return X, rows


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def lro(X, rows, seeds=1, base_col='ref', **kw):
    prac = rows.row_id.str.startswith('P').to_numpy()
    Xp, yp, routes = X[prac], rows.tt_sec[prac].to_numpy(), rows.route_id[prac].to_numpy()
    out = np.zeros(len(yp))
    for rt in np.unique(routes):
        h = routes == rt
        add = np.mean([make_lgbm(**{**META, 'random_state': s, **kw}).fit(Xp[~h], yp[~h] - Xp[base_col][~h])
                       .predict(Xp[h]) for s in range(seeds)], axis=0)
        out[h] = Xp[base_col][h].to_numpy() + add
    out = np.clip(out, 0, None)
    per = {rt: round(mae(out[routes == rt], yp[routes == rt]), 3) for rt in np.unique(routes)}
    return mae(out, yp), per


if __name__ == '__main__':
    names = available()
    print('1단계', len(names), names)
    X, rows = frame(names)
    prac = rows.row_id.str.startswith('P').to_numpy(); y = rows.tt_sec[prac].to_numpy()
    print('기준 ref', round(mae(X.ref[prac], y), 3), '| 1단계 평균(보정 없음)', round(mae(X[names].mean(axis=1)[prac], y), 3))
    for n in names:
        print(f'  {n} 혼자 {mae(X[n][prac], y):.3f}')
    for vname, kw in [('메타 + 문맥', dict()), ('메타, 문맥 없음', dict(ctx=False)), ('메타 + 문맥, 시드 3', dict(seeds=3))]:
        Xv = X if kw.get('ctx', True) else X.drop(columns=CONTEXT)
        s, per = lro(Xv, rows, seeds=kw.get('seeds', 1))
        print(f'{vname}: 일요일 {s:.3f}', per, flush=True)
