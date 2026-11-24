"""SON15 일요일(SON12 보정 + 1단계 SON1에 frac_hour2)의 노선 제외 예측을 row_id별로 저장(섞기 비교용)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15',
          ROOT / 'experiments'):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from son11 import apply_son9, fit_factor, read_frames  # noqa: E402
from son15_sunday2 import son1_frac  # noqa: E402
from common import mae  # noqa: E402

p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
son12.predict_son1 = son1_frac
sunday, x = son12.practice_inputs(p_train, p_test)
canonical = x.assign(seg_base=x.seg_wd_med / x.base)
out = pd.Series(index=sunday.index, dtype=float)
for route in sorted(sunday.route_nm.unique()):
    hold = sunday.route_nm.eq(route)
    y = sunday.loc[~hold, 'tt_sec']
    factor = fit_factor(canonical.loc[~hold], y, canonical.loc[hold], columns=son12.SON10_FEATURES)
    original = apply_son9(canonical.loc[hold], np.clip(factor, 0.3, 3.0))
    lt, st = son12.model_predictions(x.loc[~hold], y, x.loc[hold])
    out.loc[hold] = son12.blend(original, lt, st, x.loc[hold]).clip(lower=0)
print('SON15 일요일', round(mae(sunday.tt_sec, out), 3))
pd.DataFrame({'row_id': sunday.row_id, 'pred': out}).to_parquet(HERE / 'preds' / 'sun_son15.parquet')
