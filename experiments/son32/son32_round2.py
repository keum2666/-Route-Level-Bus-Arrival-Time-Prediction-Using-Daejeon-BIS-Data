"""SON32 후보: SON31(메타 2회차 all)에 메타 설정 바꾸기. 대회 노선 검증(월·화·수)을 기준으로 고름
(SON31에서 퍼블릭이 대회 쪽 검증을 따름). 실행: python experiments/son32/son32_round2.py 이름
  base:     SON31 그대로(재현)
  leaves63: 1·2회차 메타 num_leaves 31 → 63 (SON24 메타 튜닝에서 대회 22.690 → 22.669, 연습 +0.014)
  jam:      leaves63 + 그날 혼잡 지수(../son29/son29_dayjam.py, 대회 −0.008)
  jam31:    잎 31 그대로 + 그날 혼잡 지수
  log:      잎 31, 메타 목표를 log(정답) − log(avg18)로(가중치 avg18, 초 MAE에 맞춤). 초 목표 메타와 섞기용
  logjam:   log + 그날 혼잡 지수
  pw05 / pw025 / pw0: SON31 설정에서 메타 학습의 연습(prac) 행 가중치를 0.5 / 0.25 / 0으로(대회 fold에만 영향)
두 번째 인자 = 시드 시작값(기본 0). 시드만 바꿔 다시 돌려 평균하면 흔들림이 줄어듦. 0이 아니면 파일 이름에 _s값이 붙음.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son27'), str(HERE.parent / 'son29')]
VAR = sys.argv[1] if len(sys.argv) > 1 else 'leaves63'
OFF = int(sys.argv[2]) if len(sys.argv) > 2 else 0
TAG = VAR + (f'_s{OFF}' if OFF else '')
sys.argv = sys.argv[:1] + ['all']
import son27_round2 as r  # noqa: E402
import son15_stack  # noqa: E402
import son22_stack3  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST  # noqa: E402
from son18_block import NAMES  # noqa: E402

if VAR in ('leaves63', 'jam'):
    son15_stack.META['num_leaves'] = 63
_fit = son15_stack.fit_meta


def fit_meta(X, y, seed=0, sample_weight=None, **kw):  # noqa: F811  시드 시작값 OFF만큼 밀기
    if sample_weight is None:
        return _fit(X, y, seed + OFF, **kw)
    return son15_stack.make_lgbm(**{**son15_stack.META, 'random_state': seed + OFF}).fit(X, y - X.avg18, sample_weight=sample_weight)




class LogMeta:
    """로그 목표 메타. predict는 초 단위 편차(예측 − avg18)를 돌려줘 기존 코드와 같게 씀."""

    def __init__(self, X, y, seed):
        a = X.avg18.clip(lower=5).to_numpy()
        self.m = son15_stack.make_lgbm(**{**son15_stack.META, 'random_state': seed + OFF}).fit(
            X, np.log1p(np.clip(y, 0, None)) - np.log1p(a), sample_weight=a)

    def predict(self, X):
        a = X.avg18.clip(lower=5).to_numpy()
        return np.expm1(np.log1p(a) + self.m.predict(X)) - X.avg18.to_numpy()


PW = {'pw05': .5, 'pw025': .25, 'pw0': 0.0}.get(VAR)
if PW is not None:
    def _mp(cache, tr, target, seeds):
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        w = np.concatenate([np.full(len(cache[k][1]), PW if k == 'prac' else 1.0) for k in tr])
        Xv = cache[target][0]
        add = np.mean([fit_meta(Xt, yt, s, sample_weight=w).predict(Xv) for s in range(seeds)], axis=0)
        return np.clip(Xv.avg18.to_numpy() + add, 0, None)
    r.meta_pred = _mp


if VAR in ('log', 'logjam'):
    fit_meta = lambda X, y, seed=0, **kw: LogMeta(X, y, seed)  # noqa: E731,F811
r.fit_meta = fit_meta


def build(vals):
    cache = son22_stack3.cache_for(NAMES, vals)
    if VAR in ('jam', 'jam31', 'logjam'):
        from son29_dayjam import dayjam
        cache = {k: (pd.concat([X, dayjam(vals[k][1], X.avg18.to_numpy())], axis=1), y) for k, (X, y) in cache.items()}
    return cache


if __name__ == '__main__':
    vals = folds()
    cache = build(vals)
    res1, res2 = {}, {}
    (HERE / 'preds').mkdir(exist_ok=True)
    for T in vals:
        tr = r.train_days(T)
        parts, ys = [], []
        for k in tr:
            p1 = r.meta_pred(cache, [j for j in tr if j != k], k, r.SEEDS1)
            X = cache[k][0]
            parts.append(pd.concat([X, r.r2_features(vals[k][1], X, p1)], axis=1)); ys.append(cache[k][1])
        p1T = r.meta_pred(cache, tr, T, r.SEEDS1)
        XT = cache[T][0]
        XvT = pd.concat([XT, r.r2_features(vals[T][1], XT, p1T)], axis=1)
        Xt, yt = pd.concat(parts), np.concatenate(ys)
        kw = {} if PW is None else {'sample_weight': np.concatenate([np.full(len(cache[k][1]), PW if k == 'prac' else 1.0) for k in tr])}
        p2 = np.clip(XvT.avg18 + np.mean([fit_meta(Xt, yt, s, **kw).predict(XvT) for s in range(3)], axis=0), 0, None).to_numpy()
        yv = cache[T][1]
        res1[T], res2[T] = round(mae(p1T, yv), 3), round(mae(p2, yv), 3)
        print(TAG, T, '1회차', res1[T], '2회차', res2[T], flush=True)
        np.save(HERE / 'preds' / f'r2_{TAG}_{T}.npy', p2)
    for d in (res1, res2):
        d['contest'] = round(float(np.mean([d[k] for k in CONTEST])), 3)
    print(TAG, '1회차', res1); print(TAG, '2회차', res2)
