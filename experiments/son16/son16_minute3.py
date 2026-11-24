"""분 추정 강화: 한 시간대로 끝난 운행(시 경계가 없어 frac 결측, 행 약 6%)을 같은 차량의 앞·뒤 운행으로 채움.

앞 운행 마지막 행의 frac_mid2 + 남은 예상 초 → 이 운행 시작 시각 후보 1
뒤 운행 첫 행 시각 − 이 운행 예상 소요 → 시작 시각 후보 2
둘 다 있으면 평균, 하나만 있으면 그 값. 결과를 그 시간대 [h, h+1) 안으로 자르고 운행 안 누적 예상 초로 행마다 펼침.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from son14_features import add_trips  # noqa: E402
from son14_minute2 import expected_seconds, minute2_features  # noqa: E402


def minute3_features(learn, f):
    m = minute2_features(learn, f)
    d = add_trips(f.assign(_e=expected_seconds(learn, f).to_numpy(), _fm=m.frac_mid2, _fh=m.frac_hour2))
    g = d.groupby('trip')
    t = g.agg(veh=('vehicle_id', 'first'), date=('date', 'first'), h0=('arrive_hour', 'min'),
              h1=('arrive_hour', 'max'), dur=('_e', 'sum'), first_fh=('_fh', 'first'),
              last_fh=('_fh', 'last'), last_e=('_e', 'last'))
    t['end'] = t.last_fh + t.last_e / 3600            # 운행 끝(마지막 구간 도착) 시각
    same_prev = t.veh.eq(t.veh.shift()) & t.date.eq(t.date.shift())
    same_next = t.veh.eq(t.veh.shift(-1)) & t.date.eq(t.date.shift(-1))
    c1 = t.end.shift().where(same_prev)
    c2 = (t.first_fh.shift(-1) - t.dur / 3600).where(same_next)
    start = pd.concat([c1, c2], axis=1).mean(axis=1)
    single = t.h0.eq(t.h1)
    start = start.clip(lower=t.h0, upper=t.h0 + 1 - t.dur.clip(upper=3500) / 3600)
    d['_start'] = d.trip.map(start.where(single))
    cum = g._e.cumsum() - d._e
    fh3 = (d._start + cum / 3600).clip(upper=d.arrive_hour + .999)
    r = pd.DataFrame(index=d.index)
    r['frac_hour3'] = d._fh.fillna(fh3)
    r['frac_mid3'] = d._fm.fillna(fh3 + d._e / 7200)
    r['filled'] = d._fh.isna() & fh3.notna()
    return r.reindex(f.index)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent))
    from common import load_contest
    tr, _ = load_contest()
    L, V = tr[tr.date.ne('2024-09-25')], tr[tr.date.eq('2024-09-25')]
    r = minute3_features(L, V)
    m = minute2_features(L, V)
    print('결측 frac', m.frac_hour2.isna().mean().round(3), '→', r.frac_hour3.isna().mean().round(3))
    # 채운 값 정확도: 정답 통행시간으로 계산한 시각과 비교
    from son16_headway_oracle import true_clock
    sys.path.insert(0, str(HERE))
    tc = true_clock(V, V.tt_sec) / 3600
    x = r[r.filled]
    print('채운 행', len(x), '실제 시각 계산된 채운 행', tc[x.index].notna().sum())
