"""일요일 속도 신호 확인: 그날 행 구조(꽉 찬 1시간 = 시가 두 번 바뀐 사이)만으로 노선·시간대 속도를 추정.

ratio = 꽉 찬 1시간 3600초 ÷ 그 행들의 학습일 예상 소요 초 합. 노선·시간대별 중앙값(버스 여럿 평균).
정답으로 잰 실제 비율, SON15 일요일 예측의 남은 오차와 비교함(연습용 일요일).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from common import SUNDAY, load_practice  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son14_minute2 import expected_seconds  # noqa: E402


def hour_speed(learn, f, keys=('route_id', 'arrive_hour')):
    """f의 꽉 찬 1시간마다 3600 ÷ 예상 합. keys별 중앙값을 행마다 붙여 돌려줌."""
    d = add_trips(f.assign(_e=expected_seconds(learn, f).to_numpy()))
    g = d.groupby('trip')
    full = d.arrive_hour.ne(g.arrive_hour.transform('min')) & d.arrive_hour.ne(g.arrive_hour.transform('max'))
    th = d[full].groupby(['trip', 'arrive_hour'])
    per = th._e.sum().rename('esum').reset_index().merge(
        d[full].groupby(['trip', 'arrive_hour'])[list(keys)].first().reset_index(drop=True).rename(
            columns={'arrive_hour': 'h_'}), left_index=True, right_index=True)
    per['lr'] = np.log(3600 / per.esum)
    k = [c if c != 'arrive_hour' else 'arrive_hour' for c in keys]
    tab = per.groupby(k).lr.agg(['median', 'size'])
    out = d[list(keys)].join(tab, on=list(keys))
    return out['median'].reindex(f.index), out['size'].reindex(f.index)


if __name__ == '__main__':
    p_train, p_test = load_practice()
    sun = p_test[p_test.date.eq(SUNDAY)]
    ref = pd.read_parquet(HERE / 'preds' / 'sun_son15.parquet').set_index('row_id').pred
    s = sun.assign(ref=sun.row_id.map(ref).to_numpy())
    s['sp'], s['n'] = hour_speed(p_train, sun)
    s['true_lr'] = np.log(s.tt_sec.clip(lower=5) / expected_seconds(p_train, sun).clip(lower=5).to_numpy())
    s['res_lr'] = np.log(s.tt_sec.clip(lower=5) / s.ref.clip(lower=5))
    agg = s.groupby(['route_nm', 'arrive_hour']).agg(sp=('sp', 'first'), n=('n', 'first'),
                                                     true=('true_lr', 'median'), res=('res_lr', 'median'),
                                                     rows=('tt_sec', 'size')).dropna()
    print(agg.round(3).to_string())
    print('corr(sp, true)', round(agg.sp.corr(agg.true), 3), ' corr(sp, SON15 남은 오차)', round(agg.sp.corr(agg.res), 3))
