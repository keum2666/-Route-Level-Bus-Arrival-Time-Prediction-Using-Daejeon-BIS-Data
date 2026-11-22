"""SON8 제출 CSV 생성. 본선 학습 자료와 SON6 예측을 사용합니다."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son7'))
from son7 import EXPERIMENT_DIR, TEST_DATES, find_data_dir, read_data_frame, read_submission, read_train


RAW = [
    'row_id', 'route_nm', 'route_id', 'route_type', 'direction', 'interval_wd',
    'interval_sat', 'interval_sun', 'first_time', 'last_time', 'from_stop', 'to_stop',
    'from_lat', 'from_lon', 'to_lat', 'to_lon', 'stop_seq', 'dist_m', 'arrive_hour', 'date',
]
FIT_DATES = {'2024-09-23', '2024-09-24', '2024-09-25', '2024-09-28'}
EVAL_DATES = {'2024-09-26', '2024-09-27', '2024-09-29'}
ROUTE = ['route_id', 'direction']
SECTION = ROUTE + ['from_stop', 'to_stop']
CATS = ['route_id', 'direction', 'route_type', 'from_stop', 'to_stop']
GEO = ['route_progress', 'distance_from_start', 'distance_to_end', 'previous_dist',
       'next_dist', 'from_routes', 'to_routes']
HIST = ['typical_tt', 'tt_spread', 'quiet_tt_ratio', 'typical_sec_per_km',
        'hour_tt', 'hour_tt_ratio', 'hour_records', 'nearby_hour_tt']


def history_features(reference, frame, smoothing=15):
    assert set(reference['date']).isdisjoint(frame['date'])
    # Both held-out Saturday and Sunday can use a weekday reference without a change in feature meaning.
    weekday = reference.loc[pd.to_datetime(reference['date']).dt.day_of_week.lt(5)]
    group = weekday.groupby(SECTION, observed=True)['tt_sec']
    history = group.median().rename('typical_tt').to_frame()
    history['tt_spread'] = group.quantile(.75)-group.quantile(.25)
    quiet = weekday.loc[weekday['arrive_hour'].isin([5,6,21,22,23])]
    history['quiet_tt_ratio'] = quiet.groupby(SECTION, observed=True)['tt_sec'].median()/history['typical_tt'].clip(lower=5)
    columns = SECTION+['arrive_hour']
    hour = weekday.groupby(columns, observed=True)['tt_sec'].agg(['median','size'])
    near = pd.concat([weekday[columns+['tt_sec']].assign(arrive_hour=weekday['arrive_hour'].astype(int)+shift)
                      for shift in (-1,0,1)],ignore_index=True)
    near_week = near.groupby(columns, observed=True)['tt_sec'].agg(near_tt='median',near_count='size')
    x = frame[columns].join(history,on=SECTION).join(hour,on=columns).join(near_week,on=columns)
    wide = x['typical_tt'].fillna(weekday['tt_sec'].median())
    near_n = x['near_count'].fillna(0)
    exact_n = x['size'].fillna(0)
    x['nearby_hour_tt'] = (near_n*x['near_tt'].fillna(0)+12*wide)/(near_n+12)
    x['hour_tt'] = (exact_n*x['median'].fillna(0)+smoothing*x['nearby_hour_tt'])/(exact_n+smoothing)
    x['hour_tt_ratio'] = x['hour_tt']/wide.clip(lower=5)
    x['hour_records'] = exact_n
    x['typical_sec_per_km'] = wide / frame['dist_m'].clip(lower=25) * 1000
    return x[HIST]


def inputs(fit, other):
    train = pd.concat([base_features(fit),route_features(fit,fit)],axis=1)
    target = pd.concat([base_features(other),route_features(fit,other)],axis=1)
    blocks = [history_features(fit.loc[fit.date.ne(day)],fit.loc[fit.date.eq(day)])
              for day in sorted(fit.date.unique())]
    train[HIST] = pd.concat(blocks).reindex(fit.index)
    target[HIST] = history_features(fit,other)
    return train,target

def sunday_adjustment(training, sunday, current):
    reference = history_features(training, sunday, smoothing=10)['hour_tt'].to_numpy()
    saturday = training.loc[training.date.eq('2024-09-28')]
    keys = SECTION + ['arrive_hour']
    shifts = [saturday[keys].assign(arrive_hour=saturday.arrive_hour.astype(int)+i)
              for i in (-1,0,1)]
    count = pd.concat(shifts,ignore_index=True).groupby(keys,observed=True).size().rename('records')
    support = sunday[keys].join(count,on=keys)['records'].fillna(0).to_numpy()/15
    support = np.minimum(support,1.)
    difference = (current-reference)/reference.clip(10)*current
    return 0.75*np.clip(difference,0,25)*support


def route_features(reference, frame):
    keys = ROUTE + ['stop_seq']
    route = reference.groupby(keys, observed=True, as_index=False)['dist_m'].median().sort_values(keys)
    group = route.groupby(ROUTE, observed=True)
    route['route_progress'] = group.cumcount() / (group['dist_m'].transform('size') - 1).clip(lower=1)
    route['distance_from_start'] = group['dist_m'].cumsum() - route['dist_m']
    route['distance_to_end'] = group['dist_m'].transform('sum') - route['distance_from_start']
    route['previous_dist'] = group['dist_m'].shift(1)
    route['next_dist'] = group['dist_m'].shift(-1)
    usage = pd.concat([
        reference[['route_id','from_stop']].rename(columns={'from_stop':'stop'}),
        reference[['route_id','to_stop']].rename(columns={'to_stop':'stop'}),
    ]).drop_duplicates().groupby('stop', observed=True).size()
    x = frame[keys].join(route.drop(columns='dist_m').set_index(keys), on=keys)
    x['from_routes'] = frame['from_stop'].map(usage)
    x['to_routes'] = frame['to_stop'].map(usage)
    return x[GEO]


def base_features(frame):
    keys = CATS+['stop_seq','dist_m','from_lat','from_lon','to_lat','to_lon',
                'arrive_hour','interval_wd','interval_sat','interval_sun']
    x = frame[keys].copy()
    day = pd.to_datetime(frame.date).dt.day_of_week
    hour = frame['arrive_hour']
    x['is_weekend'] = day.ge(5).astype(int)
    x['peak_period'] = np.select([hour.between(7,9),hour.between(17,19)],[1,2],default=0)
    x['interval'] = np.select([day.eq(5),day.eq(6)],[x['interval_sat'],x['interval_sun']],default=x['interval_wd'])
    x['interval_ratio'] = x['interval'] / x['interval_wd'].clip(lower=1)
    x['dlat'] = x['to_lat']-x['from_lat']
    x['dlon'] = x['to_lon']-x['from_lon']
    first_minutes = frame['first_time']//100*60 + frame['first_time']%100
    last_minutes = frame['last_time']//100*60 + frame['last_time']%100
    x['minutes_after_first'] = hour*60-first_minutes
    x['minutes_before_last'] = last_minutes-hour*60
    for c in CATS:
        x[c] = x[c].astype('string').fillna('missing').astype(str)
    return x


def train_predict(train, test):
    x_train, x_test = inputs(train, test)
    model = CatBoostRegressor(
        iterations=950, depth=7, learning_rate=0.09, loss_function='MAE',
        random_seed=0, thread_count=3, allow_writing_files=False, verbose=False,
    )
    model.fit(x_train, np.log1p(train['tt_sec']), cat_features=CATS)
    return np.maximum(0., np.expm1(model.predict(x_test)))


def combine(train, test, son6, new_prediction):
    sunday = test['date'].eq('2024-09-29').to_numpy()
    prediction = 0.75*son6 + 0.25*new_prediction
    prediction[sunday] = son6[sunday] - sunday_adjustment(train, test.loc[sunday], son6[sunday])
    return np.maximum(0., np.round(prediction, 1))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='본선 train/test와 sample_submission.csv 폴더')
    parser.add_argument('--output', type=Path, default=EXPERIMENT_DIR/'SON8_submission.csv')
    args = parser.parse_args()
    directory = find_data_dir(args.data_dir)
    train = read_train(directory)
    test = read_data_frame(directory/'test.parquet', TEST_DATES, 111_563)
    test_ids = set(test['row_id'])
    sample = read_submission(directory/'sample_submission.csv', test_ids)
    son6 = read_submission(EXPERIMENT_DIR/'SON6_submission.csv', test_ids).loc[test['row_id']].to_numpy()
    pred = combine(train, test, son6, train_predict(train, test))
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError('예측한 통행시간을 확인하세요.')
    out = pd.Series(pred, index=test['row_id'], name='tt_sec').reindex(sample.index).reset_index()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    out.to_csv(temporary, index=False)
    verified = pd.read_csv(temporary, dtype={'row_id':'string'}, float_precision='round_trip')
    pd.testing.assert_frame_equal(verified, out, check_exact=True)
    temporary.replace(args.output)
    print(f'{args.output} 저장 완료 | {len(out):,}행')


if __name__ == '__main__':
    main()
