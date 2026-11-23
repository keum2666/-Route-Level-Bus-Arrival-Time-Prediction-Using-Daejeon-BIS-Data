"""Try combining SON13 and a reliable historical median on weekdays."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / 'son13'))
from son13 import predict_thu_fri
from common import SEGMENT, SUNDAY, SUBMISSIONS, TRAIN_DAYS, load_contest, load_practice, write_submission

BASE = 'SON13'
SATURDAY = '2024-09-28'
WEEKDAYS = [day for day in TRAIN_DAYS if day != SATURDAY]
BY_HOUR = SEGMENT + ['arrive_hour']
METHODS = ['중앙값 25%', '안정 구간 25%', '안정 구간 50%', '차이 제한형', '변동 구간만 보정']


def historical_anchor(train, rows):
    """Calculate all medians and counts from training weekdays only."""
    weekdays = train.loc[train.date.ne(SATURDAY)]
    day = weekdays.groupby(BY_HOUR, observed=True).tt_sec.agg(
        exact='median', count='size')
    weekdays_hourly = weekdays[BY_HOUR + ['tt_sec']]
    nearby_rows = pd.concat([weekdays_hourly.assign(arrive_hour=weekdays_hourly.arrive_hour + k)
                            for k in (-1, 0, 1)])
    grouped = nearby_rows.groupby(BY_HOUR, observed=True).tt_sec
    nearby = grouped.agg(near_time='median', near_count='size')
    nearby['spread'] = grouped.quantile(.75) - grouped.quantile(.25)
    seg = weekdays.groupby(SEGMENT, observed=True).tt_sec.median().rename('seg_median')
    raw = rows[BY_HOUR].join(day, on=BY_HOUR).join(nearby, on=BY_HOUR).join(seg, on=SEGMENT)
    seg_time = raw.seg_median.fillna(weekdays.tt_sec.median())
    near_count = raw.near_count.fillna(0)
    count = raw['count'].fillna(0)
    near_strength = near_count / (near_count + 16)
    near = raw.near_time.fillna(seg_time) * near_strength + seg_time * (1 - near_strength)
    exact_strength = count / (count + 6)
    med = raw.exact.fillna(near) * exact_strength + near * (1 - exact_strength)
    reliability = (near_count / (near_count + 16) /
                   (1 + raw.spread.fillna(np.inf) / med.clip(lower=5)))
    return med.to_numpy(), reliability.to_numpy(), near_count.to_numpy()


def candidates(train, rows, baseline):
    anchor, stable, count = historical_anchor(train, rows)
    diff = anchor - baseline
    # SON13 already has a dedicated formula for terminal layovers.
    ordinary = rows.from_name.ne(rows.to_name).to_numpy() & (count > 0)
    options = {
        BASE: baseline,
        METHODS[0]: baseline + .25 * diff * ordinary,
        METHODS[1]: baseline + .25 * stable * diff * ordinary,
        METHODS[2]: baseline + .50 * stable * diff * ordinary,
        METHODS[3]: baseline + .50 * stable * np.clip(diff, -15, 15) * ordinary,
        METHODS[4]: baseline + .25 * (1 - stable) * diff * ordinary * (count >= 12),
    }
    return pd.DataFrame(options, index=rows.index).clip(lower=1).round(1)


def contest_fold(date):
    contest, _ = load_contest()
    fit = contest.loc[contest.date.ne(date)].reset_index(drop=True)
    held = contest.loc[contest.date.eq(date)].reset_index(drop=True)
    rows = held.drop(columns='tt_sec')
    prediction = candidates(fit, rows, predict_thu_fri(fit, rows))
    errors = prediction.sub(held.tt_sec, axis=0)
    result = errors.abs().mean().rename(TRAIN_DAYS[date])
    print(f'{TRAIN_DAYS[date]}요일 폴드: ' + result.round(4).to_string().replace('\n', ' | '),
          flush=True)
    return result


def practice_set():
    train, data = load_practice()
    held = data.loc[data.date.ne(SUNDAY)].copy()
    rows = held.drop(columns='tt_sec')
    prediction = candidates(train, rows, predict_thu_fri(train, rows))
    print('연습용 목·금 모델 재현 완료', flush=True)
    return prediction.sub(held.tt_sec, axis=0).abs().assign(date=held.date)


def evaluate(jobs):
    if jobs == 1:
        contest = [contest_fold(date) for date in WEEKDAYS]
        practice = practice_set()
    else:
        with ProcessPoolExecutor(max_workers=jobs) as workers:
            contest_folds = [workers.submit(contest_fold, date) for date in WEEKDAYS]
            practice_set_future = workers.submit(practice_set)
            contest = [task.result() for task in contest_folds]
            practice = practice_set_future.result()

    results = pd.DataFrame(contest).T
    results['평일 평균'] = results.mean(axis=1)
    practice_daily = practice.groupby('date').mean().T
    practice_daily['목·금 전체'] = practice.drop(columns='date').mean()
    print('\n대회 월·화·수 날짜 폴드 MAE(초)\n' + results.round(4).to_string(), flush=True)
    print('\n연습용 목·금 MAE(초)\n' + practice_daily.round(4).to_string(), flush=True)
    return results, practice_daily


def write_candidate(method):
    train, test = load_contest()
    prior = pd.read_csv(SUBMISSIONS / 'SON13_submission.csv')
    assert list(prior) == ['row_id', 'tt_sec']
    assert prior.row_id.is_unique and set(prior.row_id) == set(test.row_id)
    base = prior.set_index('row_id').tt_sec
    aligned = test.set_index('row_id').loc[prior.row_id].reset_index()
    use = aligned.date.ne(SUNDAY)
    predictions = base.loc[aligned.row_id].to_numpy(copy=True)
    predictions[use] = candidates(train, aligned.loc[use], predictions[use])[method]
    out = write_submission(aligned, predictions, 'SON14')
    pd.testing.assert_series_equal(out.loc[~use, 'tt_sec'], prior.loc[~use, 'tt_sec'])
    print(f'일요일 SON13 예측 {(~use).sum():,}행 일치', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', default=1, type=int)
    parser.add_argument('--submission', action='store_true')
    args = parser.parse_args()
    folds, practice = evaluate(args.jobs)
    improves_contest = folds[['월', '화', '수']].lt(folds.loc[BASE, ['월', '화', '수']]).all(axis=1)
    improves_practice = practice[['2024-09-26', '2024-09-27']].lt(
        practice.loc[BASE, ['2024-09-26', '2024-09-27']]).all(axis=1)
    eligible = folds.loc[improves_contest & improves_practice, '평일 평균']
    if eligible.empty:
        print('대회와 연습용 두 검증에서 모두 개선한 후보가 없어 SON13을 유지함.')
        return

    best = eligible.idxmin()
    print(f'검증에서 선택한 후보: {best}')
    if args.submission:
        write_candidate(best)


if __name__ == '__main__':
    main()
