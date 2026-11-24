"""SON16 목·금 1단계 추가 후보. son15_grid의 33개에 성격이 다른 모델을 더해 메타 모델 입력을 늘림.
fold 예측은 preds/{이름}_{fold}.npy (fold: mon·tue·wed·prac, son15_grid와 같음).
  trip  + 운행 피처 12개(SON14-1, 혼자서는 나빴음)
  plain 분 정보 없음(SON1 피처 19개만, mcs 5 / 깊이 8)
  cat3  CatBoost(SON2 피처 24개 + frac_mid3)
  lgb1  LightGBM만(frac_mid2) / xgb1 XGBoost만(frac_mid2)
  log   로그 정답으로 학습한 LGB+XGB(frac_mid2)
  nosat 토요일 빼고 학습한 LGB+XGB(frac_mid2)
  stat20, stat60  모델 없이 구간·20분/60분 칸 중앙값(학습 데이터)
실행: python experiments/son16/son16_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE)]
from common import catboost_features, make_catboost, make_lgbm, make_xgb  # noqa: E402
from son14_features import trip_features  # noqa: E402
from common import as_category, base_features, day_of_week  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402
from son15_grid import folds, gbm, score, single, te_table  # noqa: E402

OUT = HERE / 'preds'


def cat3(learn, rows):
    from son15_minute3 import minute3_features
    x = lambda f: catboost_features(f).join(minute3_features(learn, f)[['frac_mid3']])
    return make_catboost().fit(x(learn), learn.tt_sec).predict(x(rows))


def log_gbm(learn, rows):
    x = lambda f: base_features(f).join(minute2_features(learn, f)[['frac_mid2']])
    a, b = as_category(x(learn), x(rows))
    y = np.log1p(learn.tt_sec)
    return np.expm1(np.mean([make_lgbm(min_child_samples=5).fit(a, y).predict(b),
                             make_xgb(max_depth=8).fit(a, y).predict(b)], axis=0))


NEW = {
    'log': log_gbm,
    'nosat': lambda l, r: gbm(l[day_of_week(l).ne(5)], r),
    'stat20': lambda l, r: te_table(l, r, 20).to_numpy(),
    'stat60': lambda l, r: te_table(l, r, 60).to_numpy(),
    'trip': lambda l, r: gbm(l, r, extra=[trip_features]),
    'plain': lambda l, r: gbm(l, r, cols=()),
    'cat3': cat3,
    'lgb1': lambda l, r: single(l, r, make_lgbm(min_child_samples=5)),
    'xgb1': lambda l, r: single(l, r, make_xgb(max_depth=8)),
}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or NEW:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = NEW[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)
