"""기준: SON15 일요일(SON12 방식 + 1단계 SON1에 frac_hour2)의 연습 일요일 행별 예측. 보정은 노선 하나씩 빼고 학습.
대회 일요일은 SON15 제출 파일 값. preds/sun_ref.parquet(row_id, ref)로 저장.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15',
          ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from son11 import SUNDAY, read_frames  # noqa: E402
from son12 import apply_son9, blend, fit_factor, model_predictions, SON10_FEATURES  # noqa: E402
from son15_sunday import son1_frac  # noqa: E402

if __name__ == '__main__':
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = son1_frac
    sunday, x = son12.practice_inputs(p_train, p_test)
    canonical = x.assign(seg_base=x.seg_wd_med / x.base)
    ref = pd.Series(index=sunday.index, dtype=float)
    for route in sorted(sunday.route_nm.unique()):
        hold = sunday.route_nm.eq(route)
        y = sunday.loc[~hold, 'tt_sec']
        factor = fit_factor(canonical.loc[~hold], y, canonical.loc[hold], columns=SON10_FEATURES)
        original = apply_son9(canonical.loc[hold], np.clip(factor, 0.3, 3.0))
        log_t, sec_t = model_predictions(x.loc[~hold], y, x.loc[hold])
        ref.loc[hold] = blend(original, log_t, sec_t, x.loc[hold])
    ref = ref.clip(lower=0)
    print('연습 일요일 MAE', round(float(np.mean(np.abs(ref.round(1) - sunday.tt_sec))), 3))
    sub = pd.read_csv(ROOT / 'submissions' / 'SON15_submission.csv')
    _, cs = read_frames(ROOT / 'data' / 'final', False)
    cid = cs.row_id[cs.date.eq(SUNDAY)]
    contest = sub.set_index('row_id').tt_sec.reindex(cid)
    out = pd.concat([pd.DataFrame({'row_id': sunday.row_id.to_numpy(), 'ref': ref.to_numpy()}),
                     pd.DataFrame({'row_id': cid.to_numpy(), 'ref': contest.to_numpy()})], ignore_index=True)
    out.to_parquet(HERE / 'preds' / 'sun_ref.parquet')
    print(len(out), out.ref.isna().sum())
