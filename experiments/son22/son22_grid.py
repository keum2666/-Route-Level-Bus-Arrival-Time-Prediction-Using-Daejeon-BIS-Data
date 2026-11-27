"""SON22 목·금 1단계 추가 후보: 차량 하루 순서 피처를 1단계 모델에 직접 넣기(예측에 기대지 않는 것만).
  s_seq        SON17 feats + 차량 ID + 순서 피처, LightGBM + XGBoost
  s_seq_noveh  차량 ID 없이 같은 것
fold 예측 preds/{이름}_{fold}.npy, 테스트 preds/{이름}_test.npy.
실행: python experiments/son22/son22_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son12'), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son17'), str(HERE.parent / 'son18'), str(HERE)]
from common import as_category  # noqa: E402
from son15_basepreds import weekday_rows  # noqa: E402
from son15_grid import folds, score  # noqa: E402
from son17_grid import feats, fit2  # noqa: E402
from son18_grid import VCOLS, vid  # noqa: E402
from son22_layover import seq_features  # noqa: E402

OUT = HERE / 'preds'
SEQ = ['vd_n', 'vd_dist', 'vd_lay_n', 'next_gap', 'prev_gap', 'prev2_gap', 'next2_gap', 'to_first', 'to_last',
       'vd_rows', 'vd_hours', 'prev_hour_n', 'next_hour_n']


def seq_raw(f):
    d = f.assign(lay=f.from_name.eq(f.to_name))
    r = seq_features(d)[SEQ]
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    dist = d.dist_m.astype(float)
    g = dist.groupby(key)
    r['is_lay'] = d.lay.astype(int)
    r['vb_pos'] = g.cumcount()
    r['vb_left'] = g.transform('size') - r.vb_pos - 1
    r['vb_dist_before'] = g.cumsum() - dist
    r['vb_dist_after'] = g.transform('sum') - g.cumsum()
    same_p, same_n = vd.eq(vd.shift()), vd.eq(vd.shift(-1))
    trip = (d.lay.shift().fillna(False).astype(bool) | ~same_p).cumsum()
    tsize = trip.map(trip.value_counts())
    r['trip_n'] = tsize
    r['trip_prev_n'] = tsize.shift().where(same_p)
    r['trip_next_n'] = tsize.shift(-1).where(same_n)
    return r


def model(use_veh):
    def run(learn, rows):
        def x(f):
            r = feats(learn, f).join(seq_raw(f))
            return r.assign(vehicle_id=vid(f)) if use_veh else r
        a, b = as_category(x(learn), x(rows), columns=VCOLS if use_veh else ['route_id', 'segment_id'])
        return fit2(a, b, learn.tt_sec)
    return run


NEW = {'s_seq': model(True), 's_seq_noveh': model(False)}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    train, rows = weekday_rows()
    for name in sys.argv[1:] or NEW:
        if not (OUT / f'{name}_prac.npy').exists():
            preds = {}
            for k, (l, r) in vals.items():
                preds[k] = NEW[name](l, r)
                np.save(OUT / f'{name}_{k}.npy', preds[k])
            print(name, score(preds, vals), flush=True)
        if not (OUT / f'{name}_test.npy').exists():
            np.save(OUT / f'{name}_test.npy', np.asarray(NEW[name](train, rows)))
            print(name, 'test done', flush=True)
