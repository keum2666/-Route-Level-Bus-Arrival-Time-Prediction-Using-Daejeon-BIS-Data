"""SON18 일요일 개선 후보. 기준 = SON15 일요일(SON12 방식 + 1단계 SON1에 frac_hour2), 연습 일요일 노선 하나씩 빼고 27.330.
  names  보정 모델 입력에 정류장 이름 종류(시장·청사·학교·병원·역·터미널·아파트·공원·교회 등) 추가.
         일요일엔 청사·학교 주변은 한산하고 시장·공원·교회 주변은 붐빔 → 노선이 달라도 옮겨 갈 수 있는 정보.
  avg    1단계 SON1 대신 평일 스태킹의 14개 평균처럼 LGB+XGB 여러 개(frac_mid2, cross, frac_hour2, frac_mid3) 평균.
실행: python experiments/son18/son18_sunday.py [names|avg|both ...]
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

KINDS = {
    'market': ['시장'], 'office': ['청사', '구청', '시청', '경찰서', '법원', '교육청', '공단', '산업단지', '산단'],
    'school': ['학교', '대학', '고', '초등', '중학'], 'hospital': ['병원', '의원'],
    'station': ['역'], 'terminal': ['터미널', '정류소', '차고지', '기점', '종점'],
    'apt': ['아파트', 'APT', '단지', '마을'], 'leisure': ['공원', '월드', '수목원', '동물원', '온천', '마트', '홈플러스', '이마트', '백화점'],
    'church': ['교회', '성당', '절'], 'ic': ['IC', '네거리', '사거리', '삼거리', '교차로'],
}
NAME_COLS = [f'{w}_{k}' for w in ('from', 'to') for k in KINDS]


def name_features(rows):
    r = pd.DataFrame(index=rows.index)
    for w in ('from', 'to'):
        n = rows[f'{w}_name'].fillna('').astype(str)
        for k, words in KINDS.items():
            r[f'{w}_{k}'] = n.str.contains('|'.join(words), regex=True).astype(int)
    return r


def avg_son1(train, rows):
    from son15_grid import boundary, gbm
    preds = [gbm(train, rows), gbm(train, rows, [boundary]), gbm(train, rows, cols=('frac_hour2',)),
             gbm(train, rows, cols=('frac_mid3',))]
    return np.mean(preds, axis=0)


def run(name, use_names, use_avg):
    from son11 import read_frames
    from son12 import apply_son9, blend, fit_factor, model_predictions, SON10_FEATURES
    from son15_sunday import son1_frac
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = avg_son1 if use_avg else son1_frac
    original_make, original_cols = son12.make_features, list(son12.COLUMNS)
    if use_names:
        son12.make_features = lambda t, r, b, s, c: original_make(t, r, b, s, c).join(name_features(r))
        son12.COLUMNS[:] = original_cols + NAME_COLS
    try:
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
        err = (pred - sunday.tt_sec).abs()
        per = err.groupby(sunday.route_nm).mean().round(3).to_dict()
        print(f'{name}: 일요일 {err.mean():.3f}', per, '| 1단계 base 혼자', round(float((x.base - sunday.tt_sec).abs().mean()), 3),
              flush=True)
        return sunday, pred
    finally:
        son12.make_features, son12.COLUMNS[:] = original_make, original_cols


if __name__ == '__main__':
    todo = sys.argv[1:] or ['names', 'avg', 'both']
    for t in todo:
        run(t, t in ('names', 'both'), t in ('avg', 'both'))
