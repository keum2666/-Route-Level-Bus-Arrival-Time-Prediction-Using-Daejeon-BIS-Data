"""시 경계 블록 피처를 메타 입력에 추가하는 실험.
한 운행에서 h시 행들이 앞(h−1시)·뒤(h+1시) 모두로 막혀 있으면(꽉 찬 1시간 블록), 그 블록 정답 합은 3600초 ± (앞 행·마지막 행
통행시간) 안에 있음. 14개 평균 예측의 블록 합이 3600초보다 짧으면 이 운행이 예측보다 느리다는 뜻.
메타 입력 = SON18(51개, 평균과의 차이) + blk_ratio(3600 ÷ 블록 예측 합), blk_n(블록 행 수), blk_slack(허용 폭 ÷ 3600).
한 경계만 있는 블록(운행 시작·끝)은 결측.
실행: python experiments/son18/son18_block.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son16'), str(HERE.parent / 'son17'), str(HERE)]
import son18_stack  # noqa: E402  (load 패치)
from son14_features import add_trips  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta, mae  # noqa: E402
from son16_stack import CONTEST, meta_x  # noqa: E402
from son18_basepreds import ADDED as ADDED18  # noqa: E402

NAMES = son18_stack.NAMES17 + ADDED18


def block_features(rows, pred):
    d = add_trips(rows.assign(_p=np.asarray(pred)))
    d['blk'] = (d.trip.astype(str) + '|' + d.arrive_hour.astype(str))
    g = d.groupby('blk')
    first_hour = d.groupby('trip').arrive_hour.transform('min')
    last_hour = d.groupby('trip').arrive_hour.transform('max')
    full = d.arrive_hour.gt(first_hour) & d.arrive_hour.lt(last_hour)
    s = g._p.transform('sum')
    # 블록 앞 행(이전 시 마지막 행)의 예측 = 경계 불확실 폭
    prev_p = d._p.shift().where(d.trip.eq(d.trip.shift()) & d.arrive_hour.ne(d.arrive_hour.shift()))
    slack_in = prev_p.groupby(d.blk).transform('max')
    slack_out = g._p.transform('last')
    r = pd.DataFrame(index=d.index)
    r['blk_ratio'] = (3600 / s.clip(lower=60)).where(full)
    r['blk_n'] = g._p.transform('size').where(full)
    r['blk_slack'] = ((slack_in.fillna(0) + slack_out) / 3600).where(full)
    r['blk_gap'] = ((3600 - s) / g._p.transform('size')).where(full)   # 행당 모자란 초
    return r.reindex(rows.index)


def evaluate(vals, extra=True, seeds=3):
    cache = {}
    for k in vals:
        X = meta_x(NAMES, k)
        if extra:
            X = pd.concat([X.reset_index(drop=True), block_features(vals[k][1], X.avg18.to_numpy()).reset_index(drop=True)],
                          axis=1)
        cache[k] = (X, vals[k][1].tt_sec.to_numpy())
    out = {}
    for test in vals:
        tr = [k for k in CONTEST if k != test] + (['prac'] if test != 'prac' else [])
        Xt = pd.concat([cache[k][0] for k in tr]); yt = np.concatenate([cache[k][1] for k in tr])
        Xv, yv = cache[test]
        add = np.mean([fit_meta(Xt, yt, s).predict(Xv) for s in range(seeds)], axis=0)
        out[test] = mae(np.clip(Xv.avg18 + add, 0, None), yv)
    out['contest'] = float(np.mean([out[k] for k in CONTEST]))
    return {k: round(v, 3) for k, v in out.items()}


if __name__ == '__main__':
    vals = folds()
    r = vals['wed'][1]
    b = block_features(r, meta_x(NAMES, 'wed').avg18.to_numpy())
    true = block_features(r, r.tt_sec.to_numpy())
    print('꽉 찬 블록 행 비율', round(b.blk_ratio.notna().mean(), 3),
          '| 예측 ratio 중앙값', round(b.blk_ratio.median(), 3), '정답 ratio 중앙값', round(true.blk_ratio.median(), 3),
          '| 행 잔차와 ratio 상관', round(float(pd.Series(r.tt_sec.to_numpy() / meta_x(NAMES, 'wed').avg18.to_numpy()).corr(
              b.blk_ratio.reset_index(drop=True))), 3), flush=True)
    print('SON18 (51개)', evaluate(vals, extra=False), flush=True)
    print('+ 시 경계 블록', evaluate(vals), flush=True)
