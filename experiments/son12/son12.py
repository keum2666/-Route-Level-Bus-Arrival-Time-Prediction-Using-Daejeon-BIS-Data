"""SON12 제출 CSV 생성과 연습용 노선 제외 검증."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
support = HERE if (HERE/'son11.py').is_file() else HERE.parent/'son11'
sys.path.insert(0, str(support))
from son11 import (
    FEATURES, MAX_CORRECT_DIST, SEGMENT, SUNDAY, apply_son9, errors, fit_factor,
    predict_catboost, predict_son1, read_frames, read_submission, segment_profile, write_csv,
)

SON10_FEATURES = FEATURES + ['seg_base']
RANK_FEATURES = ['wd_percentile','sat_percentile','wd_near_percentile','sat_near_percentile']
ADDITIONAL = ['stage1_disagreement','wd_tail_width','sat_tail_width']
COLUMNS = SON10_FEATURES + RANK_FEATURES + ADDITIONAL
BLEND = (0.25, 0.50, 0.25)


def empirical_distribution(reference, rows, predicted):
    """Rank a predicted duration among the histories of the same segment and hour."""
    work=reference[SEGMENT+['arrive_hour','tt_sec']].copy()
    keys=SEGMENT+['arrive_hour']
    grouped={key:np.sort(values.to_numpy()) for key,values in work.groupby(SEGMENT,observed=True)['tt_sec']}
    widths = {key: (np.quantile(values, .9)-np.quantile(values, .1)) / max(5., np.median(values))
              for key, values in grouped.items()}
    near=pd.concat([work.assign(arrive_hour=work.arrive_hour.astype(int)+offset)
                    for offset in (-1,0,1)],ignore_index=True)
    hourly={key:np.sort(values.to_numpy()) for key,values in near.groupby(keys,observed=True)['tt_sec']}
    segment_percentile=np.full(len(rows),np.nan)
    time_percentile=np.full(len(rows),np.nan)
    relative_width=np.full(len(rows),np.nan)
    for i,(key, value) in enumerate(zip(rows[keys].itertuples(index=False,name=None),predicted,strict=True)):
        same=grouped.get(key[:-1])
        if same is None:
            continue
        global_rank=(np.searchsorted(same,value,'left')+np.searchsorted(same,value,'right'))/2
        p=global_rank/len(same)
        segment_percentile[i]=p
        relative_width[i]=widths[key[:-1]]
        around=hourly.get(key)
        if around is None:
            time_percentile[i]=p
        else:
            rank=(np.searchsorted(around,value,'left')+np.searchsorted(around,value,'right'))/2
            time_percentile[i]=(rank+12*p)/(len(around)+12)
    return segment_percentile,time_percentile,relative_width


def make_features(train, rows, base, son1, catboost):
    if not set(train.date).isdisjoint(rows.date):
        raise ValueError('과거 통계는 평가 날짜를 빼고 계산해야 합니다.')
    profile = segment_profile(train, rows)
    x = pd.DataFrame({
        'base': base, 'hour': rows.arrive_hour, 'dist_m': rows.dist_m,
        'direction': rows.direction, 'stop_seq': rows.stop_seq,
        'seg_wd_med': profile.wd, 'sat_ratio': profile.sat / profile.wd,
        'free_ratio': profile.free / profile.wd,
        'iqr_ratio': (profile.q75-profile.q25)/profile.wd,
        'speed_wd': rows.dist_m/profile.wd, 'seg_base': profile.wd / base.clip(lower=5),
        'layover': rows.from_name.eq(rows.to_name),
    },index=rows.index)
    sat = train.date.eq('2024-09-28')
    for group, reference in (('wd',train.loc[~sat]),('sat',train.loc[sat])):
        segment_rank, local_rank, width = empirical_distribution(reference, rows, base)
        x[f'{group}_percentile'] = segment_rank
        x[f'{group}_near_percentile'] = local_rank
        x[f'{group}_tail_width'] = width
    x['stage1_disagreement'] = np.abs(np.asarray(son1)-np.asarray(catboost))/base.clip(lower=5)
    return x.replace([np.inf,-np.inf],np.nan)


def model_predictions(learn, observed, target):
    """Log-scale and seconds-scale corrections fitted to the same running-time baseline."""
    train_base = learn.base.clip(lower=5)
    test_base = target.base.clip(lower=5)
    log_model = LGBMRegressor(
        objective='regression_l1', learning_rate=0.03, n_estimators=350, num_leaves=13,
        min_child_samples=220, verbosity=-1, n_jobs=2, random_state=0,
    )
    log_delta = np.log1p(observed)-np.log1p(train_base)
    log_pred = log_model.fit(learn[COLUMNS], log_delta, sample_weight=np.sqrt(train_base)).predict(target[COLUMNS])
    log_factor = np.expm1(log_pred+np.log1p(test_base))/test_base

    seconds_model = CatBoostRegressor(
        iterations=450, depth=5, learning_rate=0.035, loss_function='MAE',
        thread_count=2, random_seed=0, verbose=False, allow_writing_files=False,
    )
    seconds_delta = observed-learn.base
    seconds_pred = seconds_model.fit(learn[SON10_FEATURES],seconds_delta).predict(target[SON10_FEATURES])
    seconds_factor = 1+seconds_pred/test_base
    return apply_son9(target, log_factor.clip(0.3,3.0)), apply_son9(target, seconds_factor.clip(0.3,3.0))


def blend(son10, log_pred, seconds_pred, rows):
    a,b,c = BLEND
    prediction = a*son10+b*log_pred+c*seconds_pred
    return prediction.where(rows.dist_m.le(MAX_CORRECT_DIST),son10)


def practice_inputs(train, test):
    sunday = test.loc[test.date.eq(SUNDAY)]
    unlabeled = sunday.drop(columns='tt_sec')
    son1 = pd.Series(predict_son1(train,unlabeled),index=sunday.index)
    catboost = pd.Series(predict_catboost(train,unlabeled),index=sunday.index)
    base = pd.Series(np.minimum(son1,catboost),index=sunday.index)
    return sunday, make_features(train,unlabeled,base,son1,catboost)


def validate(sunday, x):
    """재현한 SON10과 SON12의 일요일 예측을 같은 노선 제외 조건에서 비교."""
    canonical = x.assign(seg_base=x.seg_wd_med/x.base)
    reference = pd.Series(index=sunday.index,dtype=float)
    proposed = reference.copy()
    for route in sorted(sunday.route_nm.unique()):
        hold = sunday.route_nm.eq(route)
        y = sunday.loc[~hold,'tt_sec']
        factor = fit_factor(canonical.loc[~hold],y,canonical.loc[hold],columns=SON10_FEATURES)
        original = apply_son9(canonical.loc[hold],np.clip(factor,0.3,3.0))
        log_time, seconds_time = model_predictions(x.loc[~hold],y,x.loc[hold])
        reference.loc[hold] = original
        proposed.loc[hold] = blend(original,log_time,seconds_time,x.loc[hold])
    assert reference.notna().all() and proposed.notna().all()
    comparisons = {}
    for name,pred in [('SON10 재현',reference),('SON12',proposed)]:
        rounded = pred.clip(lower=0).round(1)
        comparisons[name] = {'전체':errors(sunday.tt_sec,rounded)}
        for route in sorted(sunday.route_nm.unique()):
            mask=sunday.route_nm.eq(route)
            comparisons[name][route]=errors(sunday.loc[mask,'tt_sec'],rounded.loc[mask])
    return comparisons


def read_inputs(practice_dir, contest_dir, experiment_dir):
    p_train,p_test = read_frames(practice_dir, True)
    train,test = read_frames(contest_dir, False)
    sample = read_submission(contest_dir/'sample_submission.csv',test.row_id)
    prior = {}
    for name in ('SON1','SON2','SON4','SON10'):
        predictions = read_submission(experiment_dir/f'{name}_submission.csv',test.row_id)
        prior[name] = pd.Series(predictions.loc[test.row_id].to_numpy(),index=test.index)
    return p_train,p_test,train,test,sample,prior


def final_prediction(train, test, practice_sunday, practice_features, prior):
    prediction = prior['SON10'].copy()
    sunday = test.date.eq(SUNDAY)
    rows = test.loc[sunday]
    inputs = make_features(train,rows,prior['SON4'].loc[sunday],
                           prior['SON1'].loc[sunday],prior['SON2'].loc[sunday])
    log_time, seconds_time = model_predictions(practice_features,practice_sunday.tt_sec,inputs)
    prediction.loc[sunday] = blend(prediction.loc[sunday],log_time,seconds_time,inputs).clip(lower=0)
    if not np.isfinite(prediction).all():
        raise ValueError('예측에 NaN이나 무한대가 있습니다.')
    return prediction.round(1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--practice-dir',type=Path,required=True)
    parser.add_argument('--contest-dir',type=Path,required=True)
    parser.add_argument('--experiment-dir',type=Path,default=HERE.parents[1]/'submissions')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--validate',action='store_true')
    args = parser.parse_args()
    p_train,p_test,train,test,sample,prior=read_inputs(
        args.practice_dir,args.contest_dir,args.experiment_dir)
    print('연습용 월·화·수·토로 1단계 모델 학습 중',flush=True)
    sunday,x=practice_inputs(p_train,p_test)
    if args.validate:
        print('노선 제외 SON10·SON12 일요일 검증 중',flush=True)
        print(validate(sunday,x),flush=True)
    print('연습용 전체로 보정 모델 학습 및 본선 일요일 예측 중',flush=True)
    pred=final_prediction(train,test,sunday,x,prior)
    path=args.output or args.experiment_dir/'SON12_submission.csv'
    out=write_csv(path,pred,test,sample)
    print(f'{path} | {len(out):,}행')


if __name__=='__main__':
    main()
