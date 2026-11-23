"""SON15 오차 분석: SON14-4식 LightGBM + XGBoost(frac_hour2)를 대회 월·화·토로 학습해 수요일 오차를 나눠 봄."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14'))
import numpy as np, pandas as pd
from common import load_contest
from son14_minute2 import minute2_features
from son14_features import add_trips
from son15_grid import one_pass

c, _ = load_contest()
l, r = c[c.date.ne('2024-09-25')], c[c.date.eq('2024-09-25')]
p = one_pass(l, r, ['frac_hour2'])
m = minute2_features(l, r)
d = add_trips(r)
g = d.groupby('trip'); fh, lh = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
kind = pd.Series(np.select([fh.eq(lh), d.arrive_hour.eq(fh), d.arrive_hour.eq(lh)], ['단일시간', '첫시간', '마지막시간'], '꽉찬1시간'), index=d.index).reindex(r.index)
e = pd.DataFrame({'abs': np.abs(r.tt_sec - p), 'err': p - r.tt_sec, 'route': r.route_nm, 'hour': r.arrive_hour,
                  'turn': r.from_name.eq(r.to_name), 'kind': kind, 'big': r.tt_sec.gt(300),
                  'pos': pd.cut(r.stop_seq, [0, 3, 10, 50, 1000])})
tot = e['abs'].sum()
def show(col):
    t = e.groupby(col, observed=True)['abs'].agg(['size', 'mean', 'sum'])
    t['오차비중%'] = (t['sum'] / tot * 100).round(1); t['행비중%'] = (t['size'] / len(e) * 100).round(1)
    print(t[['size', '행비중%', 'mean', '오차비중%']].round(2).to_string(), '\n')
print('수요일 MAE', round(e['abs'].mean(), 3), '| 평균 편향(예측-실제)', round(e.err.mean(), 2))
for col in ['turn', 'big', 'kind', 'route', 'pos', 'hour']:
    show(col)
