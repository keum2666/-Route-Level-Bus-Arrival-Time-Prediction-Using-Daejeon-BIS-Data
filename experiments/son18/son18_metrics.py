"""채점 규칙 점검: 개선 점수 기준선(같은 노선·방향·정류장·시간대 평균), 첨두시간 MAE, 노선별 MAE, RMSE.
평일 = SON18 메타(시 경계 블록 포함) fold 밖 예측(대회 월·화·수 하루씩 빼기 + 연습 목·금).
일요일 = 연습 일요일 노선 하나씩 빼기(son18_sunday names). 기준선은 각 fold 학습 데이터 평균.
첨두 = 도착 시각 7·8시, 17·18시(07~09시, 17~19시).
실행: python experiments/son18/son18_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son16'), str(HERE.parent / 'son17'), str(HERE)]
from son18_block import NAMES, block_features  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta  # noqa: E402
from son16_stack import CONTEST, meta_x  # noqa: E402

KEYS = ['route_id', 'direction', 'from_stop', 'to_stop']
PEAK = [7, 8, 17, 18]


def baseline(learn, rows):
    """모델 없이: 같은 노선·방향·정류장·시간대 평균. 없으면 같은 구간 평균, 그것도 없으면 노선 평균."""
    out = pd.Series(np.nan, index=rows.index)
    for keys in (KEYS + ['arrive_hour'], KEYS, ['route_id']):
        m = learn.groupby(keys).tt_sec.mean().rename('_m')
        fill = rows[keys].join(m, on=keys)._m
        out = out.fillna(fill)
    return out.fillna(learn.tt_sec.mean()).to_numpy()


def report(name, rows, pred, base):
    y = rows.tt_sec.to_numpy(); e = np.abs(pred - y); eb = np.abs(base - y)
    pk = rows.arrive_hour.isin(PEAK).to_numpy()
    per = pd.DataFrame({'r': rows.route_nm.to_numpy(), 'e': e, 'eb': eb}).groupby('r').mean().round(2)
    print(f'[{name}] 행 {len(y):,} | MAE {e.mean():.3f} (기준선 {eb.mean():.3f}, {100 * (1 - e.mean() / eb.mean()):.1f}% 개선)'
          f' | RMSE {np.sqrt(((pred - y) ** 2).mean()):.3f} (기준선 {np.sqrt(((base - y) ** 2).mean()):.3f})'
          f' | 첨두 MAE {e[pk].mean():.3f} (기준선 {eb[pk].mean():.3f}, 첨두 행 {pk.mean():.1%})'
          f' | 비첨두 {e[~pk].mean():.3f}', flush=True)
    print('   노선별 MAE(우리 / 기준선):', {r: (v.e, v.eb) for r, v in per.iterrows()}, flush=True)


def weekday(vals, seeds=3):
    cache = {}
    for k in vals:
        X = meta_x(NAMES, k)
        X = pd.concat([X.reset_index(drop=True), block_features(vals[k][1], X.avg18.to_numpy()).reset_index(drop=True)],
                      axis=1)
        cache[k] = (X, vals[k][1].tt_sec.to_numpy())
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, _ = cache[test]
        add = np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(seeds)], axis=0)
        learn, rows = vals[test]
        yield test, rows, np.clip(Xv.avg18.to_numpy() + add, 0, None), baseline(learn, rows)


if __name__ == '__main__':
    vals = folds()
    got = list(weekday(vals))
    for k, rows, p, b in got:
        report(k, rows, p, b)
    c = [g for g in got if g[0] in CONTEST]
    report('대회 월·화·수 합침', pd.concat([g[1] for g in c]), np.concatenate([g[2] for g in c]),
           np.concatenate([g[3] for g in c]))

    from son11 import read_frames
    from son18_sunday import ROOT, run
    p_train, _ = read_frames(ROOT / 'data' / 'practice', True)
    sunday, pred = run('names', True, False)
    report('연습 일요일', sunday, pred.to_numpy(), baseline(p_train, sunday))
