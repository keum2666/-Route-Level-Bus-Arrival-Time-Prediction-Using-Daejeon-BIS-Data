"""연습용 월·화·수·토로 학습해 목·금·일에서 SON4·SON6·SON8 방식을 비교."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from son8 import EVAL_DATES, FIT_DATES, RAW, combine, train_predict

experiments = Path(__file__).resolve().parents[1]
for folder in (experiments, experiments/'son5', experiments/'son6'):
    sys.path.insert(0, str(folder))

from common import predict_catboost, predict_son1
from son5 import predict_new
from son6 import lightgbm_pair
from son7 import metrics


def evaluate(directory):
    train = pd.read_parquet(directory/'train.parquet')
    held = pd.read_parquet(directory/'test.parquet')
    test = held.drop(columns='tt_sec')
    if (set(train.date) != FIT_DATES or set(test.date) != EVAL_DATES
            or len(train) != 109_891 or len(test) != 79_942):
        raise ValueError('월·화·수·토 학습 및 목·금·일 검증용 연습 파일을 지정하세요.')
    sunday = test.date.eq('2024-09-29').to_numpy()
    sun = test.loc[sunday]
    saturday = train.date.eq('2024-09-28')

    son1 = predict_son1(train, test)
    son4 = son1.copy()
    son4[sunday] = np.minimum(son1[sunday], predict_catboost(train, sun))
    topology = pd.concat([train.drop(columns='tt_sec'),test],ignore_index=True)
    models = predict_new(train, test, topology)
    son5 = (son1+models['ensemble'])/2
    son5[sunday] = np.minimum(son4[sunday],models['cat_base'][sunday])
    _, _, counts = lightgbm_pair(train.loc[~saturday], train.loc[saturday])
    pooled, per_route, _ = lightgbm_pair(train, sun, rounds=counts)
    son6 = son5.copy()
    son6[sunday] = 0.9*son5[sunday]+0.1*(pooled+per_route)/2

    new = train_predict(train[RAW+['tt_sec']], test[RAW])
    son8 = combine(train, test, son6, new)
    rows = []
    for name, prediction in [('SON4 참고',son4),('SON6 참고',son6),('SON8 후보',son8)]:
        rounded = np.round(prediction,1)
        overall = metrics(held['tt_sec'],rounded)
        weekend = metrics(held.loc[sunday,'tt_sec'],rounded[sunday])
        rows.append((name,*overall,*weekend))
    print(pd.DataFrame(rows,columns=['방식','전체 MAE','전체 RMSE','일요일 MAE','일요일 RMSE'])
          .to_string(index=False,float_format='%.5f'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--practice-dir',type=Path,
                        default=experiments.parent/'data'/'practice',help='연습용 parquet 폴더')
    evaluate(parser.parse_args().practice_dir)
