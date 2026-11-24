"""일요일: SON12 방식(1단계 = min(SON1, CatBoost) → 연습용 일요일로 학습한 보정). 1단계 SON1에 frac_hour2를 더함.
검증(연습용 일요일, 노선 하나씩 빼고 보정 학습): SON12 27.393 → 27.330.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments'):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from son11 import SUNDAY, read_frames  # noqa: E402
from common import as_category, base_features, make_lgbm, make_xgb  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402

def son1_frac(train, rows):
    """SON1과 같은 LightGBM(788) + XGBoost(881)에 frac_hour2만 더함."""
    xl = base_features(train).join(minute2_features(train, train)[['frac_hour2']])
    xr = base_features(rows).join(minute2_features(train, rows)[['frac_hour2']])
    a, b = as_category(xl, xr)
    return np.mean([make_lgbm().fit(a, train.tt_sec).predict(b), make_xgb().fit(a, train.tt_sec).predict(b)], axis=0)


def sunday(train, test, prior):
    """SON12 일요일과 같은 보정. 1단계 SON1만 frac_hour2를 넣은 모델로 바꿈(연습용·대회 모두)."""
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = son1_frac
    p_sunday, px = son12.practice_inputs(p_train, p_test)
    sun = test.date.eq(SUNDAY)
    rows = test.loc[sun]
    son1 = pd.Series(son1_frac(train, rows), index=rows.index)
    cat = prior['SON2'].loc[sun]
    base = pd.Series(np.minimum(son1, cat), index=rows.index)
    inputs = son12.make_features(train, rows, base, son1, cat)
    log_t, sec_t = son12.model_predictions(px, p_sunday.tt_sec, inputs)
    return son12.blend(prior['SON10'].loc[sun], log_t, sec_t, inputs).clip(lower=0), sun
