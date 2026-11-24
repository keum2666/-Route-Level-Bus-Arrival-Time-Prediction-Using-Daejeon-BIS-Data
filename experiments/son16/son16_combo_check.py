"""사용자 제안(시간대·출퇴근, 상행·하행, 정류장 간 거리, 통행시간)을 새로 엮은 후보를 SON15 오차와 맞대 봄.

입력: son16_diag.py가 저장한 대회 수요일 fold 예측(경로를 인자로). 10분위 구간 중앙값으로 맞췄을 때 MAE가 얼마나 주나.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from common import load_contest  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son14_minute2 import expected_seconds  # noqa: E402

CENTER = (36.3504, 127.3845)   # 대전시청(둔산) 부근


def candidates(learn, f, frac):
    d = add_trips(f.assign(_e=expected_seconds(learn, f).to_numpy(), _t=np.asarray(frac)))
    km = lambda la, lo: np.hypot((la - CENTER[0]) * 111, (lo - CENTER[1]) * 89.6)
    r = pd.DataFrame(index=d.index)
    r['inbound'] = km(d.from_lat, d.from_lon) - km(d.to_lat, d.to_lon)       # +면 도심 쪽으로 감(km)
    t = d._t.fillna(d.arrive_hour + .5)
    am = np.exp(-((t - 8.0) / 1.0) ** 2); pm = np.exp(-((t - 18.0) / 1.0) ** 2)
    r['commute_load'] = r.inbound * am - r.inbound * pm                       # 아침 도심행·저녁 외곽행 +
    r['center_km'] = km(d.from_lat, d.from_lon)
    same_p, same_n = d.trip.eq(d.trip.shift()), d.trip.eq(d.trip.shift(-1))
    r['prev_e'] = d._e.shift().where(same_p); r['next_e'] = d._e.shift(-1).where(same_n)
    r['next_speed'] = (d.dist_m.shift(-1) / d._e.shift(-1)).where(same_n)
    r['speed_e'] = d.dist_m / d._e.clip(lower=5)
    g = d.groupby('trip')._e
    r['elapsed_e'] = g.cumsum() - d._e
    r['remain_e'] = g.transform('sum') - g.cumsum()
    r['elapsed_share'] = r.elapsed_e / g.transform('sum')
    return r.reindex(f.index)


if __name__ == '__main__':
    o = pd.read_parquet(sys.argv[1])
    tr, _ = load_contest()
    L = tr[tr.date.ne('2024-09-25')]
    C = candidates(L, o, o.frac_mid2)
    res = o.tt_sec - o.pred
    base = res.abs().mean()
    for c in C:
        x = C[c]
        q = pd.qcut(x.rank(method='first'), 10, labels=False).where(x.notna(), -1)
        med = res.groupby(q).transform('median')
        print(f'{c:14s} gain {base - (res - med).abs().mean():.3f}', res.groupby(q).median().round(1).tolist())
    # 출퇴근 × 방향: 시간대별로 도심행/외곽행 남은 오차
    t = o.frac_mid2.fillna(o.arrive_hour + .5)
    band = pd.cut(t, [0, 7, 9.5, 16.5, 19.5, 24], labels=['이른', '출근', '낮', '퇴근', '저녁'])
    print(pd.DataFrame({'res': res, 'band': band, 'in': np.sign(C.inbound)}).groupby(['band', 'in'], observed=True)
          .res.agg(['median', 'mean', 'size']).round(2))
