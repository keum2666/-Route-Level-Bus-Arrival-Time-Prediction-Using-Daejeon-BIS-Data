"""SON 실험 공통 코드.

데이터 불러오기, SON1에서 정한 기본 피처 19개, 모델 정의, 제출 파일 검사·저장을 모아 둠.
각 실험(son1, son2, son3 ...)은 이 파일을 불러 쓰고, 실험마다 달라지는 부분만 자기 폴더에 둠.
"""
from __future__ import annotations

import sys
import warnings
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 40)

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / 'submissions'
CONTEST_ZIP = ROOT / '대회_학생용.zip'
PRACTICE_DIR = ROOT / 'data' / 'practice'
PRACTICE_REPO = 'CAMUS-LAB/bis-travel-time-practice'

TRAIN_DAYS = {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}
TEST_DAYS = {'2024-09-26': '목', '2024-09-27': '금', '2024-09-29': '일'}
SUNDAY = '2024-09-29'
PEAK_HOURS = {7, 8, 9, 17, 18, 19}
SEGMENT = ['route_id', 'direction', 'from_stop', 'to_stop']
N_JOBS = 4          # SON1·SON2 노트북과 같은 값. 바꾸면 예측값이 미세하게 달라질 수 있음
SON1_TREES = {'LightGBM': 788, 'XGBoost': 881}


# ---------------------------------------------------------------- 데이터
def load_contest():
    """대회 train(월·화·수·토, 정답 있음)과 test(목·금·일, 정답 없음)."""
    with ZipFile(CONTEST_ZIP) as archive:
        def read(name):
            member, = [p for p in archive.namelist()
                       if Path(p).name == name and not p.startswith('__MACOSX/')]
            return pd.read_parquet(BytesIO(archive.read(member)))
        train, test = read('train.parquet'), read('test.parquet')
    assert set(train.date) == set(TRAIN_DAYS) and set(test.date) == set(TEST_DAYS)
    return train, test


def load_practice():
    """연습용 train(월·화·수·토)과 test(목·금·일, 정답 있음). 없으면 허깅페이스에서 받음."""
    if not (PRACTICE_DIR / 'train.parquet').exists():
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=PRACTICE_REPO, repo_type='dataset', local_dir=PRACTICE_DIR)
    train = pd.read_parquet(PRACTICE_DIR / 'train.parquet')
    test = pd.read_parquet(PRACTICE_DIR / 'test.parquet')
    assert set(train.date) == set(TRAIN_DAYS) and set(test.date) == set(TEST_DAYS)
    return train, test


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


def leave_one_day_out(train, predict_fn):
    """학습 4일을 하루씩 빼서 검증. 날짜별 MAE와 '평일 평균 2/3 + 토요일 1/3' 비교 점수."""
    scores = {}
    for date, name in TRAIN_DAYS.items():
        held = train.loc[train.date.eq(date)]
        scores[name] = mae(held.tt_sec, predict_fn(train.loc[train.date.ne(date)], held))
    scores['비교 점수'] = np.mean([scores[d] for d in '월화수']) * 2 / 3 + scores['토'] / 3
    return pd.Series(scores)


# ---------------------------------------------------------------- 제출 파일
def write_submission(test, prediction, name, overwrite=False):
    """규정 형식(row_id, tt_sec)으로 검사하고 submissions/에 저장.

    이미 같은 이름의 파일이 있으면 덮어쓰지 않고 값이 같은지만 비교함(overwrite=True면 덮어씀).
    """
    submission = pd.DataFrame({'row_id': test.row_id.to_numpy(),
                               'tt_sec': np.round(np.asarray(prediction, dtype=float), 1)})
    assert np.isfinite(submission.tt_sec).all(), '예측에 NaN/inf가 있음'
    nonpositive = submission.tt_sec.le(0)
    if nonpositive.any():
        print(f'0초 이하 예측 {nonpositive.sum():,}건을 1초로 보정')
        submission.loc[nonpositive, 'tt_sec'] = 1.0
    assert list(submission) == ['row_id', 'tt_sec']
    assert submission.row_id.is_unique and len(submission) == len(test)
    assert set(submission.row_id) == set(test.row_id)

    path = SUBMISSIONS / f'{name}_submission.csv'
    if path.is_file() and not overwrite:
        old = pd.read_csv(path, dtype={'row_id': str})
        same_ids = old.row_id.tolist() == submission.row_id.tolist()
        diff = np.abs(old.tt_sec.to_numpy() - submission.tt_sec.to_numpy()) if same_ids else None
        if same_ids and diff.max() < 1e-9:
            print(f'{path.name}: 기존 파일과 {len(old):,}개 예측값이 모두 일치 (덮어쓰지 않음)')
        else:
            detail = 'row_id 순서가 다름' if not same_ids else \
                f'{(diff > 1e-9).sum():,}행 다름, 최대 차이 {diff.max():.1f}초'
            print(f'{path.name}: 기존 파일과 다름({detail}). 기존 파일을 유지함. '
                  f'바꾸려면 --overwrite')
        return submission
    SUBMISSIONS.mkdir(exist_ok=True)
    submission.to_csv(path, index=False)
    print(f'{path.name} 저장: {len(submission):,}행, row_id 누락·중복 없음, '
          f'tt_sec 범위 {submission.tt_sec.min():.1f}~{submission.tt_sec.max():.1f}초')
    return submission
