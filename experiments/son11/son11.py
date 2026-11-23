"""SON11 여행시간 예측. 제공된 본선 데이터와 연습용 데이터만 사용합니다."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

TRAIN_DATES = {'2024-09-23', '2024-09-24', '2024-09-25', '2024-09-28'}
EVAL_DATES = {'2024-09-26', '2024-09-27', '2024-09-29'}
SUNDAY = '2024-09-29'
MAX_CORRECT_DIST = 1500
PEAK_HOURS = {7, 8, 9, 17, 18, 19}
FREE_FLOW_HOURS = [5, 6, 21, 22, 23]
N_JOBS = 4
SEGMENT = ['route_id', 'direction', 'from_stop', 'to_stop']
SON1_TREES = {'LightGBM': 788, 'XGBoost': 881}
CATEGORICAL = ['route_id', 'segment_id']
STAGE2_SEEDS = range(5)
STAGE2_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200)
STRENGTH = 0.7
FEATURES = ['base', 'hour', 'dist_m', 'direction', 'stop_seq', 'seg_wd_med',
            'sat_ratio', 'free_ratio', 'iqr_ratio', 'speed_wd']
TIME = ['wd_near_ratio', 'sat_near_ratio', 'sat_to_wd_near', 'wd_hour_delta',
        'sat_hour_delta', 'near_spread', 'sat_coverage', 'peak_type']
ROUTE = ['route_progress', 'schedule_ratio', 'same_stop_type', 'weekday_meters_per_sec']

# SON1, SON2, SON3 and SON9 helpers follow the team's existing implementations.

def day_of_week(frame):
    """0=월 ... 6=일."""
    return pd.to_datetime(frame.date).dt.day_of_week


def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


# ---------------------------------------------------------------- 피처
CATEGORICAL = ['route_id', 'segment_id']


def base_features(frame, scenario=None):
    """SON1의 피처 19개. 컬럼 순서도 SON1과 같게 유지함.

    scenario='weekday' 또는 'saturday'를 주면 같은 행이 평일/토요일에 일어났다고 가정한
    피처를 만듦(SON3에서 일요일 행의 '평일이었다면·토요일이었다면' 예측에 사용).
    """
    dow = day_of_week(frame)
    r = pd.DataFrame(index=frame.index)
    r['route_id'] = frame.route_id
    r['route_type'] = frame.route_type
    r['direction'] = frame.direction
    r['interval'] = np.select([dow == 5, dow == 6], [frame.interval_sat, frame.interval_sun],
                              default=frame.interval_wd)
    for col in ['from_lat', 'from_lon', 'to_lat', 'to_lon']:
        r[col] = frame[col]
    r['dlat'] = frame.to_lat - frame.from_lat
    r['dlon'] = frame.to_lon - frame.from_lon
    r['stop_seq'] = frame.stop_seq
    r['dist_m'] = frame.dist_m
    r['arrive_hour'] = frame.arrive_hour
    r['is_weekend'] = (dow >= 5).astype(int)
    r['is_peak'] = frame.arrive_hour.isin(PEAK_HOURS).astype(int)
    if scenario == 'weekday':
        r['is_weekend'], r['interval'] = 0, frame.interval_wd
    elif scenario == 'saturday':
        r['is_weekend'], r['interval'] = 1, frame.interval_sat
    r['segment_id'] = (frame.direction.astype(str) + '|' + frame.from_stop.astype(str)
                       + '|' + frame.to_stop.astype(str))
    r['interval_delta'] = r.interval - frame.interval_wd
    r['peak_period'] = np.select([frame.arrive_hour.isin([7, 8, 9]),
                                  frame.arrive_hour.isin([17, 18, 19])], [1, 2], default=0)
    r['peak_distance'] = frame.dist_m * r.is_peak
    return r


def catboost_features(frame):
    """SON2의 CatBoost용 24개: 기본 19개 + 차량 ID, 첫차·막차 시각, 경과·잔여 시간."""
    r = base_features(frame)
    r['vehicle_id'] = frame.vehicle_id.fillna('__missing__').astype(str)
    for col in ['first_time', 'last_time']:
        r[col] = frame[col] // 100 * 60 + frame[col] % 100
    r['hours_since_first'] = (frame.arrive_hour * 60 - r.first_time) / 60
    r['hours_until_last'] = (r.last_time - frame.arrive_hour * 60) / 60
    for col in CATEGORICAL:
        r[col] = r[col].astype(str)
    return r


def as_category(learn_x, *others, columns=CATEGORICAL):
    """학습 데이터에 나온 값 기준으로 범주형 변환(LightGBM·XGBoost용)."""
    frames = [learn_x.copy()] + [o.copy() for o in others]
    for col in columns:
        if col not in learn_x:
            continue
        dtype = pd.CategoricalDtype(sorted(learn_x[col].dropna().unique()))
        for f in frames:
            f[col] = f[col].astype(dtype)
    return frames


# ---------------------------------------------------------------- 모델
def make_lgbm(n_estimators=SON1_TREES['LightGBM'], **overrides):
    import lightgbm as lgb
    params = dict(objective='regression_l1', learning_rate=.1, num_leaves=127,
                  min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8,
                  n_estimators=n_estimators, random_state=0, verbose=-1, n_jobs=N_JOBS)
    params.update(overrides)
    return lgb.LGBMRegressor(**params)


def make_xgb(n_estimators=SON1_TREES['XGBoost'], **overrides):
    import xgboost as xgb
    params = dict(objective='reg:absoluteerror', eval_metric='mae', tree_method='hist',
                  enable_categorical=True, max_depth=7, learning_rate=.08, subsample=.85,
                  colsample_bytree=.85, n_estimators=n_estimators, random_state=0, n_jobs=N_JOBS)
    params.update(overrides)
    return xgb.XGBRegressor(**params)


def make_catboost():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(loss_function='MAE', iterations=1400, depth=8, learning_rate=.1,
                             random_seed=0, thread_count=N_JOBS, verbose=False,
                             allow_writing_files=False,
                             cat_features=['route_id', 'segment_id', 'vehicle_id'])


def fit_son1(learning):
    """SON1 앙상블(LightGBM 788트리 + XGBoost 881트리)을 학습해 예측 함수를 돌려줌."""
    x_learn = base_features(learning)
    x, = as_category(x_learn)
    models = [make_lgbm().fit(x, learning.tt_sec), make_xgb().fit(x, learning.tt_sec)]

    def predict(rows, scenario=None):
        _, z = as_category(x_learn, base_features(rows, scenario))
        return np.mean([m.predict(z) for m in models], axis=0)
    return predict


def predict_son1(learning, rows):
    return fit_son1(learning)(rows)


def predict_catboost(learning, rows):
    model = make_catboost()
    model.fit(catboost_features(learning), learning.tt_sec)
    return model.predict(catboost_features(rows))

def segment_profile(train, rows):
    """학습일(월·화·수·토) 정답으로 계산한 구간별 성격. rows와 같은 순서로 돌려줌."""
    dow = day_of_week(train)
    weekday, saturday = train.loc[dow < 5], train.loc[dow == 5]
    free = train.loc[train.arrive_hour.isin(FREE_FLOW_HOURS)]
    stats = {
        'wd': weekday.groupby(SEGMENT).tt_sec.median(),      # 평일 중앙값
        'sat': saturday.groupby(SEGMENT).tt_sec.median(),    # 토요일 중앙값
        'free': free.groupby(SEGMENT).tt_sec.median(),       # 한산한 시간대(새벽·심야) 중앙값
        'q25': weekday.groupby(SEGMENT).tt_sec.quantile(.25),
        'q75': weekday.groupby(SEGMENT).tt_sec.quantile(.75),
    }
    out = rows[SEGMENT]
    for name, series in stats.items():
        out = out.join(series.rename(name), on=SEGMENT)
    return out.drop(columns=SEGMENT)

def stage_frame(train, rows, base, weekend):
    """All historical feature statistics are computed from the four train dates."""
    assert set(train.date).isdisjoint(rows.date)
    profile = segment_profile(train, rows)
    x = pd.DataFrame({
        'base': base, 'hour': rows.arrive_hour, 'dist_m': rows.dist_m,
        'direction': rows.direction, 'stop_seq': rows.stop_seq,
        'seg_wd_med': profile.wd, 'sat_ratio': profile.sat / profile.wd,
        'free_ratio': profile.free / profile.wd,
        'iqr_ratio': (profile.q75 - profile.q25) / profile.wd,
        'speed_wd': rows.dist_m / profile.wd,
        'layover': rows.from_name.eq(rows.to_name),
    }, index=rows.index)
    typical = x.seg_wd_med.clip(lower=5)
    keys = SEGMENT+['arrive_hour']
    # Adjacent hours stabilize estimates at stops that are served infrequently.
    vals = {}
    for label, part in [('wd',train.loc[~train.date.eq('2024-09-28')]),
                        ('sat',train.loc[train.date.eq('2024-09-28')])]:
        exact = part.groupby(keys,observed=True).tt_sec.agg(point='median',npoint='size')
        near = pd.concat([part[keys+['tt_sec']].assign(arrive_hour=part.arrive_hour.astype(int)+i)
                          for i in (-1,0,1)],ignore_index=True)
        g = near.groupby(keys,observed=True).tt_sec
        profile = g.agg(near='median',nnear='size')
        if label=='wd':
            profile['spread'] = g.quantile(.75)-g.quantile(.25)
        joined = rows[keys].join(exact,on=keys).join(profile,on=keys)
        prior = typical if label=='wd' else (x.sat_ratio*typical).fillna(typical)
        weight = joined.nnear.fillna(0)
        smooth = (weight*joined.near.fillna(0)+12*prior)/(weight+12)
        point_n = joined.npoint.fillna(0)
        point = (point_n*joined.point.fillna(0)+8*smooth)/(point_n+8)
        vals[label] = (smooth,point,weight)
        if label=='wd':
            x['near_spread'] = joined.spread/typical
    wd,wd_point,wd_count = vals['wd']
    sat,sat_point,sat_count = vals['sat']
    x['wd_near_ratio'] = wd/x.base.clip(lower=5)
    x['sat_near_ratio'] = sat/x.base.clip(lower=5)
    x['sat_to_wd_near'] = sat/wd.clip(lower=5)
    x['wd_hour_delta'] = (wd_point-wd)/typical
    x['sat_hour_delta'] = (sat_point-sat)/typical
    x['sat_coverage'] = np.minimum(sat_count/20,1)
    x['peak_type'] = np.select([rows.arrive_hour.between(7,9),rows.arrive_hour.between(17,19)],[1,2],default=0)
    span = train.groupby(['route_id','direction'],observed=True).stop_seq.agg(['min','max'])
    near_span = rows[['route_id','direction']].join(span,on=['route_id','direction'])
    x['route_progress'] = (rows.stop_seq-near_span['min'])/(near_span['max']-near_span['min']).clip(lower=1)
    x['schedule_ratio'] = (rows.interval_sun if weekend else rows.interval_wd)/rows.interval_sat.clip(lower=1)
    x['same_stop_type'] = x.layover.astype(int)
    x['weekday_meters_per_sec'] = x.dist_m/typical
    return x.replace([np.inf,-np.inf],np.nan)

def fit_factor(x_learn, y_learn, x_rows, columns=FEATURES, params=None, seeds=STAGE2_SEEDS):
    """목표 = 실제 ÷ 1단계 예측. 가중치를 1단계 예측으로 주면 비율의 절대오차가 초 단위 MAE와 같아짐."""
    ratio, weight = y_learn / x_learn.base, x_learn.base
    return np.mean([make_lgbm(random_state=seed, **{**STAGE2_PARAMS, **(params or {})})
                    .fit(x_learn[columns], ratio, sample_weight=weight).predict(x_rows[columns])
                    for seed in seeds], axis=0)


def apply_son9(x, factor, strength=STRENGTH, long_fallback=None):
    """배율을 strength만큼만 적용(회차 구간은 100%). 1,500m 초과 구간은 보정하지 않음.

    회차 구간은 일요일에 대기 시간이 크게 늘어나는 것이 연습용 3개 노선에서 모두 보여 줄이지 않음.
    """
    corrected = x.base * (1 + np.where(x.layover, 1.0, strength) * (factor - 1))
    fallback = x.base if long_fallback is None else long_fallback
    return corrected.where(x.dist_m <= MAX_CORRECT_DIST, fallback)

def fit_delta(learn, y, target, weekend):
    """추정할 값은 실제 통행시간과 기준 예측의 차이입니다."""
    columns = FEATURES + TIME + (ROUTE if weekend else [])
    if weekend:
        model = CatBoostRegressor(
            iterations=400, depth=5, learning_rate=0.04, thread_count=2,
            loss_function='MAE', random_seed=0, allow_writing_files=False, verbose=False,
        )
    else:
        model = LGBMRegressor(
            objective='regression_l1', learning_rate=0.035, n_estimators=300,
            num_leaves=11, min_child_samples=220, random_state=0, verbosity=-1, n_jobs=2,
        )
    delta = model.fit(learn[columns], (y-learn['base']).to_numpy()).predict(target[columns])
    return pd.Series(delta * target['base'].to_numpy() / target['base'].clip(lower=5).to_numpy(),
                     index=target.index)


def combine(base, son9, delta, features, weekend):
    proposed = (base + delta).where(features.dist_m.le(MAX_CORRECT_DIST), base)
    if weekend:
        return (0.5*son9 + 0.5*proposed).where(features.dist_m.le(MAX_CORRECT_DIST), son9)
    return (0.5*base+0.5*proposed).where(features.dist_m.le(MAX_CORRECT_DIST), son9)


def practice_features(train, test):
    features = test.drop(columns='tt_sec')
    sunday = features.date.eq(SUNDAY)
    first = pd.Series(predict_son1(train,features),index=test.index)
    cat_sun = predict_catboost(train, features.loc[sunday])
    base = first.copy()
    base.loc[sunday] = np.minimum(first.loc[sunday],cat_sun)
    return {
        weekend: stage_frame(train, features.loc[sunday.eq(weekend)],
                             base.loc[sunday.eq(weekend)], weekend)
        for weekend in (False,True)
    }


def errors(observed, prediction):
    error = observed.to_numpy() - prediction.to_numpy()
    return float(np.abs(error).mean()), float(np.sqrt(np.mean(np.square(error))))


def validate(test, practice):
    """평가 노선은 보정 모델 학습에서 제외하고 같은 행의 두 예측을 비교합니다."""
    reference = pd.Series(index=test.index,dtype=float)
    candidate = reference.copy()
    for weekend, x in practice.items():
        rows = test.loc[x.index]
        for route in sorted(rows.route_nm.unique()):
            hold = rows.route_nm.eq(route)
            x_train, x_val = x.loc[~hold], x.loc[hold]
            y = rows.loc[~hold,'tt_sec']
            original = apply_son9(x_val, fit_factor(x_train,y,x_val)) if weekend else x_val.base
            reference.loc[x_val.index] = original
            delta = fit_delta(x_train,y,x_val,weekend)
            candidate.loc[x_val.index] = combine(x_val.base,original,delta,x_val,weekend)
    assert reference.notna().all() and candidate.notna().all()
    outputs = {}
    for title,prediction in [('SON9 재현',reference),('SON11',candidate)]:
        pred = prediction.clip(lower=0).round(1)
        outputs[title] = {
            name: errors(test.loc[mask,'tt_sec'],pred.loc[mask])
            for name,mask in [('전체',test.date.notna()),('목·금',test.date.ne(SUNDAY)),
                              ('일요일',test.date.eq(SUNDAY)),
                              *[(r,test.route_nm.eq(r)) for r in sorted(test.route_nm.unique())]]
        }
    return outputs


def read_frames(directory, practice):
    train = pd.read_parquet(directory/'train.parquet')
    test = pd.read_parquet(directory/'test.parquet')
    for rows, dates in [(train,TRAIN_DATES),(test,EVAL_DATES)]:
        rows['row_id'] = rows.row_id.astype('string')
        if set(rows.date) != dates or not rows.row_id.is_unique or rows.row_id.isna().any():
            raise ValueError(f'날짜와 행 ID를 확인하세요. {directory}')
    if practice and (len(train),len(test)) != (109_891,79_942):
        raise ValueError('제공된 연습용 4개 노선 데이터를 지정하세요.')
    if not practice and ((len(train),len(test)) != (154_327,111_563) or 'tt_sec' in test):
        raise ValueError('제공된 본선 데이터를 지정하세요.')
    for rows in ((train,test) if practice else (train,)):
        if not np.isfinite(rows.tt_sec).all() or not rows.tt_sec.ge(0).all():
            raise ValueError(f'학습에 사용하는 실제 통행시간을 확인하세요. {directory}')
    return train,test


def read_submission(path, ids):
    frame = pd.read_csv(path,dtype={'row_id':'string'},float_precision='round_trip')
    if (list(frame) != ['row_id','tt_sec'] or len(frame)!=len(ids) or set(frame.row_id)!=set(ids)
            or not frame.row_id.is_unique or not np.isfinite(frame.tt_sec).all()
            or not frame.tt_sec.ge(0).all()):
        raise ValueError(f'제출 양식에 맞는 행 ID와 예측을 확인하세요. {path}')
    return frame.set_index('row_id').tt_sec


def final_prediction(train, test, practice_rows, practice, son4, son9):
    pred = son9.copy()
    for weekend, learn in practice.items():
        mask = test.date.eq(SUNDAY).eq(weekend)
        base = son4.loc[mask] if weekend else son9.loc[mask]
        target = stage_frame(train,test.loc[mask],base,weekend)
        delta = fit_delta(learn,practice_rows.loc[learn.index,'tt_sec'],target,weekend)
        pred.loc[mask] = combine(base, son9.loc[mask], delta, target, weekend).clip(lower=0)
    if not np.isfinite(pred).all():
        raise ValueError('유효하지 않은 예측값이 있습니다.')
    return pred.round(1)


def write_csv(path, prediction, test, sample):
    result = pd.Series(prediction.to_numpy(),index=test.row_id,name='tt_sec').reindex(sample.index).reset_index()
    if result.tt_sec.isna().any():
        raise ValueError('제출 양식의 행 순서를 확인하세요.')
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix='.csv',delete=False) as temp:
        temporary = Path(temp.name)
    try:
        result.to_csv(temporary,index=False)
        checked = pd.read_csv(temporary,dtype={'row_id':'string'},float_precision='round_trip')
        pd.testing.assert_frame_equal(result,checked,check_exact=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def read_inputs(practice_dir, contest_dir, experiment_dir):
    p_train,p_test = read_frames(practice_dir, True)
    train,test = read_frames(contest_dir, False)
    sample = read_submission(contest_dir/'sample_submission.csv',test.row_id)
    prior = {}
    for name in ('SON4','SON9'):
        vals = read_submission(experiment_dir/f'{name}_submission.csv',test.row_id)
        prior[name] = pd.Series(vals.loc[test.row_id].to_numpy(),index=test.index)
    return p_train,p_test,train,test,sample,prior


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--practice-dir', required=True,type=Path,help='연습용 parquet 폴더')
    parser.add_argument('--contest-dir', required=True,type=Path,help='본선 parquet 및 제출 양식 폴더')
    parser.add_argument('--experiment-dir', type=Path,default=Path(__file__).resolve().parents[2]/'submissions',
                        help='SON4와 SON9 제출 CSV 폴더')
    parser.add_argument('--output', type=Path,help='SON11 CSV 저장 경로')
    parser.add_argument('--validate',action='store_true',help='연습용 노선 제외 검증도 실행')
    args = parser.parse_args()
    p_train,p_test,train,test,sample,prior = read_inputs(
        args.practice_dir,args.contest_dir,args.experiment_dir)
    print('연습용 월·화·수·토로 1단계 모델 학습 중',flush=True)
    practice = practice_features(p_train,p_test)
    if args.validate:
        print('연습용 노선 제외 검증 중',flush=True)
        print(validate(p_test,practice),flush=True)
    pred = final_prediction(train,test,p_test,practice,prior['SON4'],prior['SON9'])
    output = args.output or args.experiment_dir/'SON11_submission.csv'
    saved = write_csv(output,pred,test,sample)
    print(f'{output} | {len(saved):,}행')


if __name__ == '__main__':
    main()
