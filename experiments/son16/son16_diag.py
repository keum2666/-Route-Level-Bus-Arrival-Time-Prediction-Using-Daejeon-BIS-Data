import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R/'son14'), str(R/'son15')]
from common import load_contest, base_features, as_category, make_lgbm, make_xgb, mae
from son14_minute2 import minute2_features
from son14_features import add_trips
tr, _ = load_contest()
m = tr.date.eq('2024-09-25'); L, V = tr[~m], tr[m]
def fit(L, V):
    xl = base_features(L).join(minute2_features(L, L)[['frac_mid2']]); xv = base_features(V).join(minute2_features(L, V)[['frac_mid2']])
    a, b = as_category(xl, xv)
    return np.mean([make_lgbm(min_child_samples=5).fit(a, L.tt_sec).predict(b), make_xgb(max_depth=8).fit(a, L.tt_sec).predict(b)], axis=0)
p = fit(L, V)
out = V.copy(); out['pred'] = p
mf = minute2_features(L, V); out = out.join(mf)
d = add_trips(V); g = d.groupby('trip')
fh, lh = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
out['kind'] = pd.Series(np.select([fh.eq(lh), d.arrive_hour.eq(fh), d.arrive_hour.eq(lh)], [3, 0, 2], 1), index=d.index)
out['trip'] = d.trip
out.to_parquet('C:/Users/USER/AppData/Local/Temp/claude/094d78e555e49d5f/950348ad-1f82-41cb-95c6-2dbe62ad34e8/scratchpad/diag_wed.parquet')
print('MAE', mae(V.tt_sec, p))
out['ae'] = (out.tt_sec - out.pred).abs()
print(out.groupby('kind').agg(n=('ae', 'size'), mae=('ae', 'mean')))
