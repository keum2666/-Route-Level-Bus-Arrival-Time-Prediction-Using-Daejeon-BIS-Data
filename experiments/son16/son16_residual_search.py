"""변수 자동 탐색: 정답 없이 만드는 변수 묶음으로 SON15의 남은 오차를 맞히는 보정 모델.

월·화 fold의 남은 오차(실제 − SON15 fold 예측)로 학습 → 수요일 fold에 보정을 더해 MAE가 줄어드는지.
(역할을 바꿔 월·수 → 화도 확인.) 보정이 효과 있으면 중요도 상위 변수가 '숨은 변수' 후보.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE)]
from common import as_category, base_features, load_contest, make_lgbm  # noqa: E402
from son14_features import add_trips, trip_features  # noqa: E402
from son14_minute2 import expected_seconds, minute2_features  # noqa: E402
from son16_combo_check import candidates  # noqa: E402
from son16_grid import OUT, boundary  # noqa: E402

DAYS = {'mon': '2024-09-23', 'tue': '2024-09-24', 'wed': '2024-09-25'}


def bank(learn, f):
    m = minute2_features(learn, f)
    r = base_features(f).join(m[['frac_mid2', 'est_minute2', 'sec_from_boundary']])
    r = r.join(trip_features(f)).join(boundary(f)).join(candidates(learn, f, m.frac_mid2))
    d = add_trips(f.assign(_e=expected_seconds(learn, f).to_numpy()))
    same_p, same_n = d.trip.eq(d.trip.shift()), d.trip.eq(d.trip.shift(-1))
    x = pd.DataFrame(index=d.index)
    x['e'] = d._e
    x['e_over_dist'] = d._e / d.dist_m.clip(lower=10)
    for k in (1, 2):
        sp, sn = d.trip.eq(d.trip.shift(k)), d.trip.eq(d.trip.shift(-k))
        x[f'prev{k}_dist'] = d.dist_m.shift(k).where(sp); x[f'next{k}_dist'] = d.dist_m.shift(-k).where(sn)
    x['gap_prev'] = (d.stop_seq - d.stop_seq.shift() - 1).where(same_p)       # 기록 빠진 정류장
    x['layover'] = (d.from_name == d.to_name).astype(int)
    x['veh_code'] = d.vehicle_id.astype('category').cat.codes
    x['veh_rows_day'] = d.groupby('vehicle_id').row_id.transform('size')
    x['route_hour_trips'] = d.groupby(['route_id', 'direction', 'arrive_hour']).trip.transform('nunique')
    x['stop_hour_all'] = d.groupby(['from_stop', 'arrive_hour']).row_id.transform('size')
    return r.join(x.reindex(f.index))


if __name__ == '__main__':
    tr, _ = load_contest()
    frames = {}
    for k, day in DAYS.items():
        m = tr.date.eq(day)
        f = tr[m]
        b = bank(tr[~m], f)
        b['_res'] = f.tt_sec - np.load(OUT / f'son15_{k}.npy')
        b['_y'] = f.tt_sec; b['_p'] = np.load(OUT / f'son15_{k}.npy')
        frames[k] = b
        print(k, 'bank', b.shape, flush=True)
    for test_k in ['wed', 'tue', 'mon']:
        trn = pd.concat([frames[k] for k in DAYS if k != test_k])
        tst = frames[test_k]
        cols = [c for c in trn.columns if not c.startswith('_')]
        a, b = as_category(trn[cols], tst[cols])
        mdl = make_lgbm(n_estimators=300, learning_rate=.03, num_leaves=31, min_child_samples=200,
                        colsample_bytree=.5).fit(a, trn._res)
        corr = mdl.predict(b)
        base = np.abs(tst._y - tst._p).mean()
        out = {s: round(float(np.abs(tst._y - tst._p - s * corr).mean()), 3) for s in (0.5, 1.0)}
        print(test_k, 'SON15', round(float(base), 3), '보정 후', out, flush=True)
        imp = pd.Series(mdl.booster_.feature_importance('gain'), index=cols).sort_values(ascending=False)
        print('  중요도 상위', (imp / imp.sum()).head(10).round(3).to_dict(), flush=True)
