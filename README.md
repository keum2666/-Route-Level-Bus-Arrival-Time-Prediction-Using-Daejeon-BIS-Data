# 대전광역시 BIS 데이터를 활용한 노선별 버스 도착시간 예측(ETA)

## 1. 개요

1) 목표: 버스가 한 정류장에 도착한 뒤 다음 정류장에 도착할 때까지 걸린 시간(`tt_sec`, 초)을 예측함

2) 범위
    - 기간: 2024-09-23(월) ~ 09-29(일), 7일. 학습은 월·화·수·토, 평가는 목·금·일
    - 예측 단위: 정류장 → 바로 다음 정류장 한 구간
    - 노선: 대회 5개 노선. 연습용 데이터는 이와 겹치지 않는 4개 노선
    - 모델: 앙상블 계열만 사용(XGBoost, LightGBM, CatBoost, RandomForest 등)

3) 데이터 소개
    - 한 행: **버스 한 대가 정류장 A에 도착해서 다음 정류장 B에 도착하기까지**의 기록 하나임
    - 파생 변수: 요일, 주말 여부 같은 파생 변수는 없으므로 필요하면 직접 만들어야 함
    - 정답: `tt_sec`는 원본의 두 도착 시각(초 단위) 차이로 계산함

## 2. 파일 구성

1) 연습용 데이터 (`data/practice/`): 노트북 사용법을 익히는 용도
    - `train.csv` / `train.parquet`: 학습용. 입력 + 정답(`tt_sec`), 109,891행
    - `test.csv` / `test.parquet`: 평가용. 입력 + 정답(스스로 채점해 보는 용도), 79,942행
    - 노선: **102, 511, 605, 1번**
    - 형식: CSV와 parquet은 내용이 같음. parquet이 작고 빨라서 노트북은 parquet을 읽음

2) 대회 데이터 (`data/final/`, 대회 시작 때 공개)
    - `train`: 학습용. 입력 + 정답, 154,327행
    - `test`: 평가용. 입력만(**정답 없음**), 111,563행
    - `sample_submission.csv`: 제출 형식 예시(모든 행에 학습 평균을 채움), 111,563행
    - 노선: 5개. 연습용 노선과 겹치지 않으며 유형·길이가 서로 다름
    - 제출 형식: `row_id`, `tt_sec` 두 컬럼(평가 행마다 예측한 통행시간, 초)

## 3. 컬럼 설명

| 컬럼 | 의미 |
| --- | --- |
| `row_id` | 행 ID (연습용 `PTR..`/`PTE..`, 대회 `FTR..`/`FTE..`) |
| `route_id` | 노선 ID |
| `route_nm` | 노선 번호 |
| `route_type` | 노선 유형 코드: 1 급행, 2 간선, 3 지선, 4 외곽, 5 마을, 6 첨단, 7 광역 |
| `vehicle_id` | 차량 ID |
| `direction` | 상하행 구분: 0 상행, 1 하행 |
| `interval_wd`, `interval_sat`, `interval_sun` | 배차간격(분): 평일, 토요일, 일요일 |
| `first_time`, `last_time` | 평일 기점 기준 첫차·막차 출발 시각(HHMM, 예: 545 = 05:45) |
| `from_stop`, `from_name`, `from_lat`, `from_lon` | 출발 정류장 ID, 이름, 위도, 경도 |
| `to_stop`, `to_name`, `to_lat`, `to_lon` | 도착 정류장 ID, 이름, 위도, 경도 |
| `stop_seq` | 출발 정류장이 노선(해당 방향)에서 몇 번째 정류장인지 |
| `dist_m` | 두 정류장 사이 거리(m) |
| `date` | 출발 정류장 도착 날짜 (YYYY-MM-DD) |
| `arrive_hour` | 출발 정류장 도착 **시**(0~23) |
| **`tt_sec`** | **정답.** 출발 정류장 도착 → 도착 정류장 도착 소요 시간(초). 출발 정류장 정차시간 포함 |

## 4. 시작하기

```bash
git clone https://github.com/camuslab/bis-travel-time-practice
cd bis-travel-time-practice
```

- **Python 3.12 환경이 필요함.** 3.11 이하이거나 3.15에서는 패키지 설치가 실패함. 수업용 콘다 환경을 새로 만들어 씀:
    ```bash
    conda create -n bis python=3.12 -y
    ```
    VS Code에서 노트북을 열고 오른쪽 위 커널 선택에서 `bis`를 고름
- `notebooks/baseline_lightgbm.ipynb`를 VS Code에서 열고, 사용할 콘다 환경을 커널로 고른 뒤 위에서부터 실행함
    - 첫 코드 셀(1-0)이 `requirements.txt`의 패키지를 설치함. 처음 한 번만 실행하고 커널을 재시작함
    - 다음 셀(1-1)이 허깅페이스에서 데이터를 `data/practice/`로 내려받음
- 데이터는 용량 때문에 이 레포에 포함하지 않고 허깅페이스에서 받음: [연습용 데이터](https://huggingface.co/datasets/CAMUS-LAB/bis-travel-time-practice)
- 맥에서 LightGBM을 불러올 때 `libomp.dylib` 오류가 나면 `brew install libomp`를 한 번 실행함
- 노트북 구성
    - **Part 1. 데이터**: 패키지 설치 → 허깅페이스에서 받기 → 불러오기 → 둘러보기
    - **Part 2. 모델**: 날짜 단위 검증 → 평균 예측 → 피처 만들기 → LightGBM → 제출 파일 만들기와 채점
- 연습용 데이터로 한 번 끝까지 돌려 본 뒤, 1-1 셀의 `PHASE`를 `'final'`로 바꾸면 대회 데이터로 같은 노트북이 돌아감

## 5. 폴더 구성

```
bis-travel-time-practice/
├─ README.md            과제 안내 (이 문서)
├─ EVALUATION.md        평가 기준, 제출 방법, 리더보드 규칙
├─ requirements.txt
├─ data/                데이터 폴더 (내려받은 파일이 들어감, git에는 올리지 않음)
│  ├─ practice/         연습용 데이터 (train, test)
│  └─ final/            대회 데이터 (대회 시작 때 받음)
├─ docs/
│  └─ 실습_정리.md       실습 내용 정리 (무엇을 예측하고 어떻게 나누고 채점하는지)
├─ eda/                 연습용 노선 분석 노트북과 결과
├─ experiments/         팀 제출 실험. 제출 하나마다 폴더 하나 (설명 md + 실행 py)
│  ├─ common.py         공통 코드 (데이터 불러오기, 기본 피처 19개, 모델, 제출 파일 검사)
│  ├─ son1/             son1.md, son1.py
│  ├─ son2/             son2.md, son2.py
│  ├─ son3/             son3.md, son3.py, son3_experiments.py
│  ├─ son4/             son4.md, son4.py, son4_experiments.py
│  ├─ son5/             son5.md, son5.py (팀원 제출을 재현한 코드)
│  ├─ son6/             son6.md, son6.py, son6_experiments.py
│  ├─ son7/             son7.md, son7.py, son7_experiments.py
│  ├─ son8/             son8.md, son8.py, son8_experiments.py
│  ├─ son9/             son9.md, son9.py, son9_experiments.py
│  ├─ son10/            son10.md, son10.py, son10_experiments.py
│  ├─ son11/            son11.md, son11.py
│  ├─ son12/            son12.md, son12.py
│  ├─ son13/            son13.md, son13.py, son13_experiments.py
│  ├─ son14/            son14.md, son14.py·son14_2~4.py(SON14-1~4), 피처·그리드 코드
│  ├─ son15/            son15.md, son15.py, 1단계 모델·스태킹·분 채우기·일요일 코드
│  ├─ son16/            son16.md, son16.py, 추가 1단계 모델·일요일 스태킹 실험
│  ├─ son17/            son17.md, son17.py, 추가 1단계 모델 7개
│  ├─ son18/            son18.md, son18.py, 추가 1단계 모델 6개(노선×방향별 등)
│  ├─ son19/            son19.md, son19.py, 일요일 보정 배율 90%, 평일 후보 실험(효과 없음)
│  ├─ son20/            son20.md, son20.py, 일요일 보정 섞는 비율 0.2:0.4:0.4, 시간표·회차 확인
│  ├─ son21/            son21.md, son21.py, 일요일 보정 모델 추가
│  ├─ son22/            son22.md, son22.py, 차량 하루 순서 피처(목·금 메타·일요일 보정)
│  ├─ son23/            son23.md, son23.py, 일요일 1단계를 차량 순서 모델로 바꾼 예측 반 섞기
│  ├─ son24/            son24.md, son24.py, 일요일 base CatBoost에도 차량 순서 피처(세 base 1/3씩)
│  ├─ son25/            son25.md, son25.py, 목·금 회차 행 전용 모델 섞기, 일요일 base 다섯 개
│  ├─ son26/            son26.md, son26_bases.py, 일요일 base 더 늘리기(효과 없음, 제출 안 함)
│  ├─ son27/            son27.md, son27.py, son27_round2.py, 목·금 메타 2회차
│  ├─ son28/            son28.md, son28.py, son28_sunround2.py, 일요일 보정 2회차
│  ├─ son29/            son29.md, 1등 차이 줄이기 확인(CatBoost 메타·그날 혼잡·일요일 블록, 제출 안 함)
│  ├─ son30/            son30.md, 평일 메타를 일요일 base로(안 됨)
│  ├─ son31/            son31.md, son31.py, 목·금 2회차 all만(확인용)
│  ├─ son32/            son32.md, son32.py, son32_round2.py, 목·금 메타 잎 63 + 그날 혼잡 지수
│  ├─ son33/            son33.md, son33.py, SON31·SON32 반반 평균(두 검증 모두 개선)
│  ├─ son34/            son34.md, son34_stage1.py, 1단계에 그날 정보·데이터 구조 다시 보기(안 됨)
│  ├─ son35/            son35.md, son35_sunjam.py, 일요일 혼잡 지수·평일 로그 메타(안 됨)
│  ├─ son36/            son36.md, son36.py, SON33 + 로그 메타 0.25(프라이빗 보험용)
│  └─ son37/            son37.md, son37.py, SON33의 SON31 절반을 연습 가중치 0.5 메타로
├─ src/
│  └─ evaluate.py       제출 파일 채점 (MAE, RMSE, 첨두시간, 노선별)
├─ notebooks/           실습 노트북과 실험 노트북
└─ submissions/         제출 파일 저장 위치
```

## 6. 제출 방법

1) 예측 결과를 `row_id`, `tt_sec` 두 컬럼의 CSV로 저장함

2) `test`의 모든 `row_id`에 예측값이 하나씩 있어야 함. `row_id`가 빠지거나 같은 `row_id`가 두 번 나오면 채점되지 않음 (제출 횟수에는 세지 않음)

3) 연습용 데이터: `test`에 정답이 들어 있으니 직접 채점해 봄
    ```bash
    python src/evaluate.py --submission submissions/my_submission.csv --labels data/practice/test.csv
    ```

4) 대회 데이터: `test`에 정답이 없음. 제출 방식과 리더보드 규칙은 [EVALUATION.md](EVALUATION.md)를 참고함

## 팀 실험 기록

제출 하나마다 `experiments/sonN/` 폴더에 설명(`sonN.md`)과 실행 코드(`sonN.py`)를 둠. 새 실험도 같은 방식으로 추가함.

| 제출 | 내용 | 설명 | 코드 | 대회 퍼블릭 MAE |
|---|---|---|---|---|
| SON1 | LightGBM + XGBoost 평균, 피처 19개. 대회·연습 노선 매칭 포함 | [son1.md](experiments/son1/son1.md) | [son1.py](experiments/son1/son1.py) | 25.198 |
| SON2 | 목·금은 SON1, 일요일만 CatBoost | [son2.md](experiments/son2/son2.md) | [son2.py](experiments/son2/son2.py) | 24.887 |
| SON3 | 목·금은 SON1, 일요일은 연습용 노선의 일요일로 배운 보정을 곱함 | [son3.md](experiments/son3/son3.md) | [son3.py](experiments/son3/son3.py) | 24.596 |
| SON4 | 목·금은 SON1, 일요일은 SON1과 CatBoost 예측 중 작은 값. 연습용을 학습에 쓰지 않음 | [son4.md](experiments/son4/son4.md) | [son4.py](experiments/son4/son4.py) | 24.806 |
| SON5 | 목·금은 SON1과 새 앙상블 반반, 일요일은 세 예측 중 작은 값. 연습용을 쓰지 않음 | [son5.md](experiments/son5/son5.md) | [son5.py](experiments/son5/son5.py) (재현) | 24.853 |
| SON6 | 목·금은 SON5, 일요일은 SON5 90% + 새 LightGBM(전체 노선 + 노선별 평균) 10% | [son6.md](experiments/son6/son6.md) | [son6.py](experiments/son6/son6.py) | 24.820 |
| SON7 | 목·금은 SON2, 일요일은 SON5 기준으로 새 모델이 더 짧게 예측한 행만 절반 반영 | [son7.md](experiments/son7/son7.md) | [son7.py](experiments/son7/son7.py) | 미기록 |
| SON8 | 목·금은 SON6 75% + 새 CatBoost 25%, 일요일은 SON6를 구간의 평일 통행시간과 비교해 제한적으로 줄임 | [son8.md](experiments/son8/son8.md) | [son8.py](experiments/son8/son8.py) | 24.755 |
| SON9 | 목·금은 SON1, 일요일은 SON4 예측에 연습용 일요일로 배운 보정 배율을 70%만 곱함 | [son9.md](experiments/son9/son9.md) | [son9.py](experiments/son9/son9.py) | 24.557 |
| SON10 | 목·금은 SON8, 일요일은 SON9 보정 모델에 피처 1개(구간 평일 중앙값 ÷ 1단계 예측)를 더해 다시 학습 | [son10.md](experiments/son10/son10.md) | [son10.py](experiments/son10/son10.py) | 24.497 |
| SON11 | 목·금은 SON9에 연습용 목·금으로 배운 LightGBM 보정 50%, 일요일은 SON4에 CatBoost 보정을 더한 값과 SON9를 반반 | [son11.md](experiments/son11/son11.md) | [son11.py](experiments/son11/son11.py) | 미기록 |
| SON12 | 목·금은 SON10, 일요일은 SON10 25% + 새 LightGBM 보정 50% + 새 CatBoost 보정 25% | [son12.md](experiments/son12/son12.md) | [son12.py](experiments/son12/son12.py) | 24.472 |
| SON13 | 목·금은 LightGBM(min_child_samples=10)+XGBoost 85% + SON8 CatBoost 15%, 회차 구간은 학습일 중앙값과 반반. 일요일은 SON12 | [son13.md](experiments/son13/son13.md) | [son13.py](experiments/son13/son13.py) | 24.421 |
| SON14-1 | SON13 + 목·금 운행 피처 12개(같은 버스·같은 시간대에 지난 정류장 수·거리 등) | [son14.md](experiments/son14/son14.md) | [son14.py](experiments/son14/son14.py) | 미제출 |
| SON14-2 | SON13 + 목·금 시간대 안 위치 2개 + 시간대 종류 | [son14.md](experiments/son14/son14.md) | [son14_2.py](experiments/son14/son14_2.py) | 미제출 |
| SON14-3 | SON13 + 목·금 `frac_hour`(거리로 추정한 몇 시 몇 분쯤) | [son14.md](experiments/son14/son14.md) | [son14_3.py](experiments/son14/son14_3.py) | 미기록 |
| SON14-4 | SON13 + 목·금 `frac_hour2`(구간 통행시간 누적으로 추정한 몇 시 몇 분쯤). 대회 평일 3-fold 23.422 → 23.165 | [son14.md](experiments/son14/son14.md) | [son14_4.py](experiments/son14/son14_4.py) | 24.219 |
| SON15 | 목·금은 스태킹: 모델 33개(피처 구성이 다른 LGB+XGB 14개 + RF·ET·CatBoost·큰 모델·분위수 등)의 날짜 fold 예측으로 LightGBM 메타 모델을 학습해 14개 평균을 보정. 일요일은 SON12 방식에 1단계 SON1 + `frac_hour2` | [son15.md](experiments/son15/son15.md) | [son15.py](experiments/son15/son15.py) | 24.050 |
| SON16 | SON15 스태킹에 1단계 모델 5개(운행 피처, 분 정보 없음, CatBoost+분 채우기, LGB만, XGB만) 추가, 메타 입력을 14개 평균과의 차이로. 대회 평일 3-fold 22.905 → 22.864. 일요일은 SON15와 같음 | [son16.md](experiments/son16/son16.md) | [son16.py](experiments/son16/son16.py) | 24.002 |
| SON17 | SON16 스태킹에 1단계 모델 7개(구간 ID 없음, 차량 ID, 앞뒤 구간 중앙값, 얕은 나무, extra_trees, 노선별, 다른 데이터로만 학습) 추가. 대회 평일 3-fold 22.864 → 22.811. 일요일은 SON16과 같음 | [son17.md](experiments/son17/son17.md) | [son17.py](experiments/son17/son17.py) | 23.985 |
| SON18 | SON17 스태킹에 1단계 모델 6개(노선×방향별 학습 등) + 메타 입력에 시 경계 블록 피처. 대회 평일 3-fold 22.811 → 22.762. 일요일은 보정에 정류장 이름 종류 추가(연습 일요일 27.330 → 27.292) | [son18.md](experiments/son18/son18.md) | [son18.py](experiments/son18/son18.py) | 23.951 |
| SON19 | 목·금은 SON18 그대로. 일요일 보정에서 로그 LightGBM·초 CatBoost 보정 배율을 70% 대신 90% 적용(연습 일요일 27.292 → 27.222) | [son19.md](experiments/son19/son19.md) | [son19.py](experiments/son19/son19.py) | 23.933 |
| SON20 | SON19에서 일요일 세 보정을 섞는 비율을 0.25:0.5:0.25 → 0.2:0.4:0.4(연습 일요일 27.222 → 27.184) | [son20.md](experiments/son20/son20.md) | [son20.py](experiments/son20/son20.py) | 23.921 |
| SON21 | SON20에서 일요일 보정 섞기를 SON10 0 : 로그 LightGBM 0.375 : 초 CatBoost 0.5 : 초 CatBoost(입력 전부, 새로) 0.125로(연습 일요일 27.184 → 27.151) | [son21.md](experiments/son21/son21.md) | [son21.py](experiments/son21/son21.py) | 23.900 |
| SON22 | SON21에서 목·금 메타 입력에 차량 하루 순서·시 블록 위치 피처 추가(대회 평일 22.762 → 22.690, 연습 목·금 25.694 → 25.616), 일요일 보정 입력에 차량 하루 피처 6개 추가(연습 일요일 27.151 → 27.112) | [son22.md](experiments/son22/son22.md) | [son22.py](experiments/son22/son22.py) | 23.815 |
| SON23 | SON22에서 일요일만: 1단계 SON1식 자리를 차량 순서 모델(s_seq_noveh)로 바꾼 같은 보정을 반 섞기(연습 일요일 27.112 → 26.960) | [son23.md](experiments/son23/son23.md) | [son23.py](experiments/son23/son23.py) | 23.778 |
| SON24 | SON23에서 일요일만: base의 CatBoost에도 차량 순서 피처를 넣은 세 번째 보정을 더해 세 base 1/3씩(연습 일요일 26.960 → 26.879) | [son24.md](experiments/son24/son24.md) | [son24.py](experiments/son24/son24.py) | 미기록 |
| SON25 | SON24에서 목·금 회차 행만 회차 전용 모델 0.25 섞기(대회 평일 22.690 → 22.685, 연습 25.616 → 25.564), 일요일 base 다섯 개 1/5씩(26.879 → 26.827) | [son25.md](experiments/son25/son25.md) | [son25.py](experiments/son25/son25.py) | 23.722 |
| SON27 | SON25에서 목·금 메타를 한 번 더: 1회차 예측으로 시 블록·차량 피처를 다시 계산해 2회차 메타, 두 버전 반반(대회 평일 22.696 → 22.662, 연습 25.621 → 25.616) | [son27.md](experiments/son27/son27.md) | [son27.py](experiments/son27/son27.py) | 23.710 |
| SON28 | SON27에서 일요일만: 다섯 base 보정 각각을 1회차 예측으로 만든 피처로 한 번 더(연습 일요일 26.827 → 26.779) | [son28.md](experiments/son28/son28.md) | [son28.py](experiments/son28/son28.py) | 23.701 |
| SON31 | SON28에서 목·금만 2회차 all 버전 그대로(대회 평일 22.662 → 22.653, 연습 25.616 → 25.641, 확인용) | [son31.md](experiments/son31/son31.md) | [son31.py](experiments/son31/son31.py) | 23.696 |
| SON32 | SON31에서 목·금 메타 잎 31 → 63 + 그날 혼잡 지수(대회 평일 22.653 → 22.632, 연습 25.641 → 25.678) | [son32.md](experiments/son32/son32.md) | [son32.py](experiments/son32/son32.py) | 미기록 |
| SON33 | SON31과 SON32 반반 평균. 두 검증 모두 개선(대회 평일 22.653 → 22.631, 연습 25.641 → 25.634), 프라이빗 대비 | [son33.md](experiments/son33/son33.md) | [son33.py](experiments/son33/son33.py) | **23.690** |
| SON36 | SON33 75% + 로그 목표 메타 25%(연습 25.634 → 약 25.597, 대회 22.631 → 약 22.638), 프라이빗 보험용 | [son36.md](experiments/son36/son36.md) | [son36.py](experiments/son36/son36.py) | 미기록 |
| SON37 | SON33의 SON31 절반을 메타 연습 가중치 0.5 버전으로(대회 22.631 → 22.624, 연습 같음) | [son37.md](experiments/son37/son37.md) | [son37.py](experiments/son37/son37.py) | 23.698 |

대회 퍼블릭 RMSE는 SON8 49.905초, SON9 47.876초, SON10 47.460초, SON12 47.430초, SON13 47.156초, SON14-4 46.814초, SON15 47.046초, SON16 47.085초, SON17 47.070초, SON18 47.002초, SON19 46.932초, SON20 46.762초, SON21 46.557초, SON22 46.222초, SON23 46.126초, SON25 45.693초, SON27 45.693초, SON28 45.630초, SON31 45.655초, SON33 45.602초, SON37 45.596초임.
n**최종 결과: SON33 프라이빗 MAE 23.627(퍼블릭 23.690), 프라이빗 1등.** 제출 27회.

```bash
python experiments/son3/son3.py     # 검증 표 출력 후 submissions/SON3_submission.csv 저장
```

- 노트북: [연습용 4개 노선 분석](eda/eda_102_511.ipynb), [노선 유형화·앙상블·SHAP·대회 노선 매칭](notebooks/route_type_ensemble.ipynb), [SON2 검증](notebooks/son2_validation.ipynb), [SON3 실행](notebooks/son3.ipynb), [SON4 실행](notebooks/son4.ipynb), [SON6 실행](notebooks/son6.ipynb), [SON7 실행](notebooks/son7.ipynb), [SON8 실행](notebooks/son8.ipynb), [SON9 실행](notebooks/son9.ipynb), [SON10 실행](notebooks/son10.ipynb), [SON11 실행](notebooks/son11.ipynb), [SON12 실행](notebooks/son12.ipynb), [SON13 실행](notebooks/son13.ipynb)
- 실습 내용 정리: [docs/실습_정리.md](docs/실습_정리.md)

Python 3.12 환경에 `requirements.txt`의 패키지와 Jupyter 커널용 `ipykernel`을 설치함. EDA 노트북에는 `seaborn`도 필요함. 연습용 데이터는 위 실습 안내에 따라 내려받음(SON3 코드는 없으면 자동으로 받음). 대회 원본은 저장소 루트의 `대회_학생용.zip`에 있고, 예측 CSV는 `submissions/`에 있음. 대회 자료와 제출 파일이 담겨 있으므로 이 저장소는 비공개로 유지함.
