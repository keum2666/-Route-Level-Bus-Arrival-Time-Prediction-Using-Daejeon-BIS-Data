"""SON15 일요일 실험 2: SON12 일요일의 1단계 SON1(LightGBM + XGBoost)에 frac_hour2를 넣고 보정을 다시 학습.

SON12 1단계 = min(SON1, CatBoost). 여기서 SON1만 frac_hour2를 넣은 모델로 바꿈. 보정 모델·혼합은 SON12와 같음.
검증: 연습용 일요일, 노선 하나씩 빼고 보정 학습(SON12와 같음). '1단계만' 열은 보정 전 기본 예측의 MAE.
실행: python experiments/son15/son15_sunday2.py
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
from son11 import read_frames  # noqa: E402
from common import as_category, base_features, make_lgbm, make_xgb, mae  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402

ORIGINAL = son12.predict_son1


def son1_frac(train, rows):
    """SON1과 같은 LightGBM(788) + XGBoost(881)에 frac_hour2만 더함."""
    xl = base_features(train).join(minute2_features(train, train)[['frac_hour2']])
    xr = base_features(rows).join(minute2_features(train, rows)[['frac_hour2']])
    a, b = as_category(xl, xr)
    return np.mean([make_lgbm().fit(a, train.tt_sec).predict(b), make_xgb().fit(a, train.tt_sec).predict(b)], axis=0)


def main():
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    for name, fn in [('SON12 (기준)', ORIGINAL), ('1단계 SON1 + frac_hour2', son1_frac)]:
        son12.predict_son1 = fn
        sunday, x = son12.practice_inputs(p_train, p_test)
        res = son12.validate(sunday, x)['SON12']
        print(f'{name:<26} 1단계만 {mae(sunday.tt_sec, x.base):.3f} | 보정 후 일요일 {res["전체"][0]:.3f} | ' +
              ' '.join(f'{k}:{v[0]:.3f}' for k, v in res.items() if k != '전체'), flush=True)
    son12.predict_son1 = ORIGINAL


if __name__ == '__main__':
    main()
