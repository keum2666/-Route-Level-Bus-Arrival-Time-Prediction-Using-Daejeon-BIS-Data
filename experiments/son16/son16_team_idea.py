"""팀원 제안 확인.
일요일: 보정 모델(SON12 log 모델 입력)에 같은 구간·시간대(±1시)의 토요일 기록 중앙값 ÷ 1단계 예측, 그 행 수를 추가.
        기존에는 토요일 정보가 구간 전체 비율(sat_ratio)·순위·폭뿐이었음. 연습 일요일, 노선 하나씩 빼고 검증(기준 27.330).
평일:   같은 구간·시의 날짜별(월·화·수) 중앙값 흩어짐(표준편차 ÷ 중앙값, 최대 − 최소 ÷ 중앙값)을 피처로 넣은 LGB+XGB를
        1단계 모델(dayvar)로 만들어 fold 예측 저장 → son16_stack에서 확인.
실행: python experiments/son16/son16_team_idea.py [sunday|weekday]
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
from common import day_of_week  # noqa: E402

SEG = ['route_id', 'direction', 'from_stop', 'to_stop']


def sat_hour(train, rows, base):
    sat = train[day_of_week(train).eq(5)]
    near = pd.concat([sat.assign(arrive_hour=sat.arrive_hour + o) for o in (-1, 0, 1)])
    g = near.groupby(SEG + ['arrive_hour']).tt_sec.agg(['median', 'size'])
    r = rows[SEG + ['arrive_hour']].join(g, on=SEG + ['arrive_hour'])
    return pd.DataFrame({'sat_hour_base': (r['median'] / np.asarray(base).clip(5)).to_numpy(),
                         'sat_hour_n': r['size'].fillna(0).to_numpy()}, index=rows.index)


def sunday_check():
    import son12
    from son11 import read_frames
    from son12 import apply_son9, blend, fit_factor, model_predictions, SON10_FEATURES
    from son15_sunday import son1_frac
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = son1_frac
    original_make, original_cols = son12.make_features, list(son12.COLUMNS)

    def make_plus(train, rows, base, son1, cat):
        return original_make(train, rows, base, son1, cat).join(sat_hour(train, rows, base))
    for name, extra in [('기준', []), ('+ 시간대별 토요일', ['sat_hour_base', 'sat_hour_n'])]:
        son12.make_features = make_plus
        son12.COLUMNS[:] = original_cols + extra
        sunday, x = son12.practice_inputs(p_train, p_test)
        canonical = x.assign(seg_base=x.seg_wd_med / x.base)
        pred = pd.Series(index=sunday.index, dtype=float)
        for route in sorted(sunday.route_nm.unique()):
            hold = sunday.route_nm.eq(route)
            y = sunday.loc[~hold, 'tt_sec']
            factor = fit_factor(canonical.loc[~hold], y, canonical.loc[hold], columns=SON10_FEATURES)
            original = apply_son9(canonical.loc[hold], np.clip(factor, 0.3, 3.0))
            log_t, sec_t = model_predictions(x.loc[~hold], y, x.loc[hold])
            pred.loc[hold] = blend(original, log_t, sec_t, x.loc[hold])
        pred = pred.clip(lower=0).round(1)
        per = {r: round(float(np.mean(np.abs(pred[sunday.route_nm.eq(r)] - sunday.tt_sec[sunday.route_nm.eq(r)]))), 3)
               for r in sorted(sunday.route_nm.unique())}
        print(f'{name}: 일요일 {np.mean(np.abs(pred - sunday.tt_sec)):.3f}', per, flush=True)
    son12.make_features, son12.COLUMNS[:] = original_make, original_cols


def day_var(learn):
    wd = learn[day_of_week(learn).lt(5)]
    daily = wd.groupby(SEG + ['arrive_hour', 'date']).tt_sec.median()
    g = daily.groupby(level=list(range(len(SEG) + 1)))
    t = pd.DataFrame({'dv_sd': g.std() / g.median().clip(lower=5), 'dv_range': (g.max() - g.min()) / g.median().clip(lower=5)})

    def fn(f):
        return f[SEG + ['arrive_hour']].join(t, on=SEG + ['arrive_hour'])[['dv_sd', 'dv_range']]
    return fn


def weekday_check():
    from son15_grid import folds, gbm, score
    vals = folds(); out = HERE / 'preds'
    preds = {}
    for k, (l, r) in vals.items():
        preds[k] = gbm(l, r, extra=[day_var(l)])
        np.save(out / f'dayvar_{k}.npy', preds[k])
    print('dayvar 혼자', score(preds, vals), flush=True)


if __name__ == '__main__':
    which = sys.argv[1:] or ['sunday', 'weekday']
    if 'sunday' in which:
        sunday_check()
    if 'weekday' in which:
        weekday_check()
