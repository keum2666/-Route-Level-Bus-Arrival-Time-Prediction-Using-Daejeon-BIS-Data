"""회차(종점 대기) 행을 1시간 합 제약으로 맞힐 수 있는지 확인.
차량 하루 행을 순서대로 보고, 회차 행이 들어 있는 h시 묶음이 (1) 그 차량 하루의 처음·마지막 시가 아니고 (2) 묶음 안과 앞뒤 경계 행이
모두 정류장으로 이어져 있으면, 그 시의 통행시간 합 ≈ 3600초. → 회차 ≈ 3600 − 나머지 행 예측 합.
실행: python experiments/son20/son20_layover.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', ''):
    sys.path.insert(0, str(HERE.parent / p) if p else str(HERE.parent))


def layover_fill(rows, pred):
    """rows 순서(차량·시간 순) 그대로. 돌려줌: 제약으로 구한 회차 추정(쓸 수 없으면 NaN), 묶음 크기."""
    d = rows.reset_index(drop=True).copy()
    d['p'] = np.asarray(pred, dtype=float)
    d['veh'] = d.vehicle_id.astype(str) + '|' + d.date.astype(str)
    d['lay'] = d.from_name.eq(d.to_name)
    same_next = d.veh.eq(d.veh.shift(-1))
    cont = d.to_stop.eq(d.from_stop.shift(-1)) & same_next          # 이 행 → 다음 행 이어짐
    d['blk'] = d.veh + '|' + d.arrive_hour.astype(str)
    g = d.groupby('veh').arrive_hour
    interior = d.arrive_hour.gt(g.transform('min')) & d.arrive_hour.lt(g.transform('max'))
    # 묶음 앞 경계: 묶음 첫 행의 앞 행이 이어져야 함 / 묶음 안 모든 연결 / 묶음 마지막 행 → 다음 행 이어짐
    first = d.blk.ne(d.blk.shift()); last = d.blk.ne(d.blk.shift(-1))
    prev_cont = cont.shift().fillna(False).astype(bool)
    ok_row = np.where(first, prev_cont, True) & np.where(last, cont, cont)
    ok = pd.Series(ok_row, index=d.index).groupby(d.blk).transform('all') & interior
    nlay = d.lay.groupby(d.blk).transform('sum')
    s_other = (d.p * ~d.lay).groupby(d.blk).transform('sum')
    est = (3600 - s_other).where(ok & d.lay & nlay.eq(1))
    return est.to_numpy(), ok.to_numpy()


def check(name, rows, pred):
    y = rows.tt_sec.to_numpy(); p = np.asarray(pred, dtype=float)
    lay = rows.from_name.eq(rows.to_name).to_numpy()
    est_true, _ = layover_fill(rows, np.where(lay, 0, y))   # 나머지 행에 정답을 넣으면 (상한)
    est, ok = layover_fill(rows, p)
    m = ~np.isnan(est)
    print(f'[{name}] 회차 행 {lay.sum():,} ({lay.mean():.2%}), 제약 쓸 수 있는 회차 {m.sum():,} ({m.sum() / max(lay.sum(), 1):.1%})'
          f' | 그 행들 MAE: 모델 {np.abs(p - y)[m].mean():.1f}, 제약(나머지 정답) {np.abs(est_true - y)[m].mean():.1f},'
          f' 제약(나머지 예측) {np.abs(est - y)[m].mean():.1f} | 전체 회차 모델 MAE {np.abs(p - y)[lay].mean():.1f}', flush=True)
    for clip in (True,):
        new = p.copy(); new[m] = np.clip(est[m], 0, None)
        print(f'   전체 MAE {np.abs(p - y).mean():.3f} → 제약으로 바꾸면 {np.abs(new - y).mean():.3f}'
              f' | 반반 {np.abs(np.where(m, (new + p) / 2, p) - y).mean():.3f}', flush=True)


if __name__ == '__main__':
    import son18_stack  # noqa: F401
    from son15_grid import folds
    from son16_stack import meta_x
    from son18_block import NAMES
    vals = folds()
    for k in ('mon', 'tue', 'wed', 'prac'):
        check(k, vals[k][1], meta_x(NAMES, k).avg18.to_numpy())
    from son19_sunday import inputs
    sunday, x = inputs()
    F = np.load(HERE.parent / 'son19' / 'preds' / 'sunday_F.npy')
    base = x.base.to_numpy(); lay = x.layover.to_numpy(); long_ = x.dist_m.to_numpy() > 1500
    c = lambda i, st: base * (1 + np.where(lay, 1.0, st) * (F[:, i] - 1))
    o = np.where(long_, base, c(0, .7)); p = np.clip(np.where(long_, o, .2 * o + .4 * c(1, .9) + .4 * c(2, .9)), 0, None)
    check('연습 일요일', sunday, p)
