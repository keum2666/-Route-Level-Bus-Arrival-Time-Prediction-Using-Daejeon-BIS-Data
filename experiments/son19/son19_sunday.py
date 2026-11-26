"""SON19 일요일 개선 후보. 기준 = SON18 일요일(SON12 방식 보정 + 정류장 이름 종류), 연습 일요일 노선 하나씩 빼고 27.292.
SON12 보정 = 0.25 × SON10 배율 보정 + 0.5 × 로그 LightGBM + 0.25 × 초 CatBoost. 세 배율 모두 70%만 적용(회차 구간 100%),
1,500m 넘는 구간은 보정 안 함. 이 고정값들을 노선 제외 검증으로 다시 확인하고, 토요일 전용 모델 입력도 시험.
1단계 입력은 한 번만 만들어 preds/sunday_cache.pkl에 저장(10분쯤).
실행: python experiments/son19/son19_sunday.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son11', ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14',
          ROOT / 'experiments' / 'son15', ROOT / 'experiments' / 'son18', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from son11 import MAX_CORRECT_DIST, STRENGTH, fit_factor, read_frames  # noqa: E402
from son12 import SON10_FEATURES  # noqa: E402
from son15_sunday import son1_frac  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402

CACHE = HERE / 'preds' / 'sunday_cache.pkl'
COLS = son12.COLUMNS + NAME_COLS


def inputs():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = son1_frac
    original = son12.make_features
    son12.make_features = lambda t, r, b, s, c: original(t, r, b, s, c).join(name_features(r))
    sunday, x = son12.practice_inputs(p_train, p_test)
    son12.make_features = original
    # 토요일만으로 학습한 1단계(SON1과 같은 모델) → 일요일에 더 가까운 기준
    sat = p_train[p_train.date.eq('2024-09-28')]
    x['sat_model'] = son1_frac(sat, sunday.drop(columns='tt_sec'))
    x['sat_model_ratio'] = x.sat_model / x.base.clip(lower=5)
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps((sunday, x)))
    return sunday, x


def factors(x_learn, y, x_hold, cols, seeds=(0,)):
    """세 보정 배율(적용 전)을 돌려줌: SON10 배율, 로그 LightGBM, 초 CatBoost."""
    canon_l = x_learn.assign(seg_base=x_learn.seg_wd_med / x_learn.base)
    canon_h = x_hold.assign(seg_base=x_hold.seg_wd_med / x_hold.base)
    f10 = fit_factor(canon_l, y, canon_h, columns=SON10_FEATURES)
    tb, hb = x_learn.base.clip(lower=5), x_hold.base.clip(lower=5)
    logs = []
    for s in seeds:
        m = LGBMRegressor(objective='regression_l1', learning_rate=0.03, n_estimators=350, num_leaves=13,
                          min_child_samples=220, verbosity=-1, n_jobs=8, random_state=s)
        logs.append(m.fit(x_learn[cols], np.log1p(y) - np.log1p(tb), sample_weight=np.sqrt(tb)).predict(x_hold[cols]))
    flog = np.expm1(np.mean(logs, axis=0) + np.log1p(hb)) / hb
    secs = []
    for s in seeds:
        m = CatBoostRegressor(iterations=450, depth=5, learning_rate=0.035, loss_function='MAE', thread_count=8,
                              random_seed=s, verbose=False, allow_writing_files=False)
        secs.append(m.fit(x_learn[SON10_FEATURES], y - x_learn.base).predict(x_hold[SON10_FEATURES]))
    fsec = 1 + np.mean(secs, axis=0) / hb
    return [np.clip(np.asarray(f), 0.3, 3.0) for f in (f10, flog, fsec)]


def loro(sunday, x, cols, seeds=(0,)):
    out = np.zeros((len(sunday), 3))
    for route in sorted(sunday.route_nm.unique()):
        hold = sunday.route_nm.eq(route).to_numpy()
        fs = factors(x.loc[~hold], sunday.tt_sec[~hold], x.loc[hold], cols, seeds)
        out[hold] = np.column_stack(fs)
    return out


def predict(x, F, w=(0.25, 0.5, 0.25), strength=STRENGTH, max_dist=MAX_CORRECT_DIST, layover=1.0):
    base = x.base.to_numpy(); s = np.where(x.layover, layover, strength)
    comp = base[:, None] * (1 + s[:, None] * (F - 1))
    long_ = x.dist_m.to_numpy() > max_dist
    son10 = np.where(long_, base, comp[:, 0])
    blended = w[0] * son10 + w[1] * comp[:, 1] + w[2] * comp[:, 2]
    return np.clip(np.where(long_, son10, blended), 0, None).round(1)


def show(name, sunday, p):
    e = np.abs(p - sunday.tt_sec.to_numpy())
    per = pd.Series(e).groupby(sunday.route_nm.to_numpy()).mean().round(3).to_dict()
    print(f'{name:38s} {e.mean():.3f}', per, flush=True)
    return e.mean()


if __name__ == '__main__':
    sunday, x = inputs()
    y = sunday.tt_sec.to_numpy()
    print('1단계 base 혼자', round(float(np.abs(x.base - y).mean()), 3),
          '| 토요일 모델 혼자', round(float(np.abs(x.sat_model - y).mean()), 3),
          '| 1,500m 넘는 행', f'{(x.dist_m > MAX_CORRECT_DIST).mean():.1%}', flush=True)
    F = loro(sunday, x, COLS)
    show('SON18 재현', sunday, predict(x, F))
    for s in (0.6, 0.8, 0.9, 1.0):
        show(f'적용 비율 {s}', sunday, predict(x, F, strength=s))
    for w in ((0, .67, .33), (.25, .75, 0), (.2, .4, .4), (0, 1, 0), (0, 0, 1), (1 / 3, 1 / 3, 1 / 3)):
        show(f'섞는 비율 {tuple(round(v, 2) for v in w)}', sunday, predict(x, F, w=w))
    for d in (1000, 2500, 99999):
        show(f'보정 거리 한도 {d}m', sunday, predict(x, F, max_dist=d))
    show('회차 구간 70%', sunday, predict(x, F, layover=STRENGTH))
    F5 = loro(sunday, x, COLS, seeds=range(3))
    show('보정 모델 시드 3', sunday, predict(x, F5))
    Fs = loro(sunday, x, COLS + ['sat_model_ratio'])
    show('+ 토요일 모델 비율 입력', sunday, predict(x, Fs))
