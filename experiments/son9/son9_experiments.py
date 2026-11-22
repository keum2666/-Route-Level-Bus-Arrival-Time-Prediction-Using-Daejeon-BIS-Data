"""SON9을 정하기까지 비교한 일요일 보정 설계(채택하지 않은 것 포함).

연습용 노선을 하나씩 숨기고 나머지 3개 노선의 일요일로 보정을 배워, 숨긴 노선의 일요일 MAE를 봄.
평균뿐 아니라 4개 노선 각각에서 나빠지지 않는지를 같이 확인함.

실행:  python experiments/son9/son9_experiments.py   (약 10분)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son3'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SUNDAY, load_practice
from son3 import stage1
from son9 import BASIC, PROFILE, apply, features, fit_factor

SCENARIO = ['p_wd', 'p_sat', 'wd_ratio', 'satp_ratio']
FEATURE_SETS = {
    '16개(SON3와 같은 구성)': BASIC + PROFILE + SCENARIO + ['p_cat', 'cat_ratio'],
    '12개: 가정 예측 4개 제외': BASIC + PROFILE + ['p_cat', 'cat_ratio'],
    '12개: SON1·CatBoost 비율': BASIC + PROFILE + ['son1_ratio', 'cat_ratio'],
    '11개: CatBoost 비율만': BASIC + PROFILE + ['cat_ratio'],
    '10개: 기본 + 구간 성격 (채택)': BASIC + PROFILE,
}


def held_out_factor(sun, x, columns, params=None, seeds=range(3)):
    """노선 하나씩 숨기고 배운 보정 배율(실제 ÷ base의 예측)."""
    factor = pd.Series(index=sun.index, dtype=float)
    for route in sorted(sun.route_nm.unique()):
        hold = sun.route_nm.eq(route).to_numpy()
        factor[hold] = fit_factor(x[~hold], sun.tt_sec[~hold], x[hold], columns, params, seeds)
    return factor


def main():
    p_train, p_test = load_practice()
    print('1단계 예측 계산 중 ...', flush=True)
    s1 = stage1(p_train, p_test)
    sun = p_test.loc[p_test.date.eq(SUNDAY)]
    s1 = s1.loc[sun.index]
    son1, son4 = s1.p_act, np.minimum(s1.p_act, s1.p_cat)
    table = {}

    def score(name, prediction):
        error = (sun.tt_sec - prediction).abs()
        table[name] = {**error.groupby(sun.route_nm).mean().to_dict(), '전체': error.mean()}
        print(f'  {name}: {error.mean():.3f}', flush=True)

    score('SON1 (보정 없음)', son1)
    score('SON4 (둘 중 작은 값, 보정 없음)', son4)

    x1 = features(sun, s1, p_train, son1)
    f1 = held_out_factor(sun, x1, FEATURE_SETS['16개(SON3와 같은 구성)'])
    score('SON3: SON1 기준 · 16개', apply(x1, f1, 1.0))
    score('SON3 + 긴 구간만 SON4 값', apply(x1, f1, 1.0, long_fallback=son4))

    x4 = features(sun, s1, p_train, son4)
    factors = {}
    for name, columns in FEATURE_SETS.items():
        factors[name] = held_out_factor(sun, x4, columns)
        score(f'SON4 기준 · {name}', apply(x4, factors[name], 1.0))

    chosen = '10개: 기본 + 구간 성격 (채택)'
    for label, params in {'잎 7개': dict(num_leaves=7), '잎 31개': dict(num_leaves=31),
                          '잎 최소 400행': dict(min_child_samples=400),
                          '150트리': dict(n_estimators=150), '600트리': dict(n_estimators=600)}.items():
        score(f'SON4 기준 · {chosen} · {label}',
              apply(x4, held_out_factor(sun, x4, FEATURE_SETS[chosen], params), 1.0))
    for strength in (.7, .5, .3):
        score(f'SON4 기준 · {chosen} · 배율 {strength:.0%}만 적용', apply(x4, factors[chosen], strength))
    for strength in (.7, .5):
        score(f'SON3 · 배율 {strength:.0%}만 적용', apply(x1, f1, strength))
    score(f'SON3와 [SON4 기준 · {chosen}] 평균', (apply(x1, f1, 1.0) + apply(x4, factors[chosen], 1.0)) / 2)

    print('\n연습용 일요일 MAE(초), 숨긴 노선별')
    print(pd.DataFrame(table).T.round(2).to_string())


if __name__ == '__main__':
    main()
