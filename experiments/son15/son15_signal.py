"""버스 느림 지수에 실제 신호가 있는지 확인: 수요일에서 SON14-4식 예측 대비 실제가 얼마나 긴지(실제/예측)를
trip_factor 구간별로 봄. 신호가 있으면 trip_factor가 클수록 실제/예측도 커져야 함."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'son14')); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import load_contest, mae
from son15_grid import one_pass
from son15_slow import slow_features

c, _ = load_contest()
l, r = c[c.date.ne('2024-09-25')], c[c.date.eq('2024-09-25')]
p = one_pass(l, r, ['frac_hour2'])
s = slow_features(l, r)
k = pd.DataFrame({'y': r.tt_sec, 'p': p, 'tf': s.trip_factor, 'wf': s.win_factor})
k['ratio'] = k.y / k.p.clip(lower=5)
print('trip_factor 있는 행', round(k.tf.notna().mean(), 3), '| win_factor 있는 행', round(k.wf.notna().mean(), 3))
k['bin'] = pd.qcut(k.tf, 5)
print(k.groupby('bin', observed=True).agg(n=('y', 'size'), 실제합_예측합=('y', 'sum'), p=('p', 'sum'),
      ratio_median=('ratio', 'median')).assign(실제합_예측합=lambda t: (t.실제합_예측합 / t.p).round(3)).drop(columns='p'))
base = mae(k.y, k.p)
for a in (0.25, 0.5, 1.0):
    adj = np.where(k.tf.notna(), k.p * (1 + a * (k.tf - 1)), k.p)
    print(f'예측 × (1 + {a}·(trip_factor-1)) 사후 보정: MAE {base:.3f} → {mae(k.y, adj):.3f}')
