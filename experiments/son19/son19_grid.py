"""SON19 목·금 1단계 추가 후보: 피처 묶음 모델.
SON18 피처 탐색에서 한 모델에 더하면 나빠졌던 피처 묶음도, veh처럼 '다른 판단을 하는 모델'로 두면 메타에 도움이 될 수 있음.
모두 veh(차량 ID 포함) 기반 + 피처 묶음, LightGBM + XGBoost 평균. fold 예측은 preds/{이름}_{fold}.npy.
  g_trip     + 운행 피처(운행 안 순번·행 수 등)
  g_vehday   + 그날 그 차량 몇 번째 운행·행·첫 행 이후 시간
  g_headway  + 같은 구간·같은 시 지나간 버스 수
  g_combo    + 첨두·서비스·배차 조합 평균
  g_place    + 정류장 이름 종류 + 노선 안 위치 + 거리/분
  g_all      + vehday·headway·정류장 이름·노선 안 위치·경계 전부
  rdir_veh   노선×방향마다 + 차량 ID
  rdir_place 노선×방향마다 + 차량 ID + 정류장 이름 종류 + 노선 안 위치
실행: python experiments/son19/son19_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE.parent / 'son17'),
                str(HERE.parent / 'son18'), str(HERE)]
from common import as_category  # noqa: E402
from son15_grid import folds, score  # noqa: E402
from son17_grid import feats, fit2  # noqa: E402
from son18_featsearch import GROUPS  # noqa: E402
from son18_grid import VCOLS, vid  # noqa: E402

OUT = HERE / 'preds'


def with_groups(groups):
    def model(learn, rows):
        fns = [GROUPS[g](learn) for g in groups]

        def x(f):
            r = feats(learn, f).assign(vehicle_id=vid(f))
            for fn in fns:
                r = r.join(fn(f))
            return r
        a, b = as_category(x(learn), x(rows), columns=VCOLS)
        return fit2(a, b, learn.tt_sec)
    return model


def per_rdir(groups):
    inner = with_groups(groups)

    def model(learn, rows):
        out = pd.Series(np.nan, index=rows.index)
        for (rid, d), r in rows.groupby(['route_id', 'direction']):
            out[r.index] = inner(learn[learn.route_id.eq(rid) & learn.direction.eq(d)], r)
        return out.to_numpy()
    return model


NEW = {
    'g_trip': with_groups(['trip']),
    'g_vehday': with_groups(['vehday']),
    'g_headway': with_groups(['headway']),
    'g_combo': with_groups(['combo']),
    'g_place': with_groups(['names', 'order', 'distmin']),
    'g_all': with_groups(['vehday', 'headway', 'names', 'order', 'boundary']),
    'rdir_veh': per_rdir([]),
    'rdir_place': per_rdir(['names', 'order']),
}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or NEW:
        if (OUT / f'{name}_prac.npy').exists():
            continue
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = NEW[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)
