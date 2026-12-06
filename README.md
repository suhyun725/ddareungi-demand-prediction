# 따릉이 시간대별 대여량 예측 (2025)

서울시 공공자전거 **따릉이**의 2025년 전체 대여이력(약 3,737만 건)을 시간 단위로 집계하고, 기상청 서울 관측 날씨와 결합해 **시간대별 대여량을 예측**하는 데이터 분석 프로젝트입니다.

## 1. 분석 목표
- 시간대, 요일·공휴일, 날씨(기온, 강수, 일사 등)가 따릉이 대여량에 어떤 영향을 주는지 파악
- 회귀 모델 3종(Linear Regression, Random Forest, Gradient Boosting)으로 시간별 대여량을 예측하고 성능 비교

## 2. 데이터
| 데이터 | 출처 | 기간 / 규모 |
|---|---|---|
| 서울특별시 공공자전거 대여이력 정보 | [서울 열린데이터광장](https://data.seoul.go.kr/dataList/OA-15182/F/1/datasetView.do) | 2025.01 ~ 2025.12, 월별 CSV 12개 (약 7GB, 37,372,654건) |
| 종관기상관측(ASOS) 시간자료, 서울(108) | [기상자료개방포털](https://data.kma.go.kr/) | 2025.01.01 ~ 2025.12.31, 8,760시간 |

원본 대여이력 CSV는 용량이 커서(월 300~750MB) 저장소에 포함하지 않았습니다. 대신 시간별로 집계한 결과 `data/hourly_counts_2025.csv`와 날씨 데이터 `data/asos_seoul_108_hourly_2025.csv`를 포함해, 바로 모델을 재현할 수 있습니다.

## 3. 분석 방법
1. **집계** (`src/aggregate_hourly.py`): 월별 CSV를 한 파일씩, `대여일시` 열만 청크 단위로 읽어 시간별 대여 건수로 집계 (메모리 절약)
2. **결합 및 전처리** (`src/model.py`): 시간 기준으로 날씨와 병합. 강수량·적설·일사의 빈칸은 '없음'이므로 0으로, 기온·습도 등의 결측은 선형 보간
3. **파생변수**: 시간(Hour), 월(Month), 요일(Weekday), 주말·공휴일 여부(IsHoliday, 2025년 설·추석 연휴, 임시공휴일, 대선일 포함)
4. **EDA**: 상관계수, 시간대별·월별 패턴, 강수량별 평균 대여량
5. **모델링**: 미래 예측 상황을 반영해 **시간순 분할** (학습 1/1~10/19, 검증 10/20~12/31, 80:20). 평가지표 R², RMSE, MAE

## 4. 결과
| 모델 | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.289 | 2,582 | 1,889 |
| **Random Forest** | **0.852** | **1,176** | **671** |
| Gradient Boosting | 0.850 | 1,187 | 879 |

![실제 vs 예측](results/03_pred.png)

### 주요 발견
- **변수 중요도**: 시간대(0.46) > 기온(0.17) > 강수량(0.11) > 주말·공휴일(0.10) ≈ 일사량(0.10)
- **출퇴근 패턴**: 평일은 8시, 18시에 대여가 집중되고, 주말·공휴일은 오후에 완만하게 많음
- **비의 영향**: 비가 오지 않을 때 시간당 평균 4,510건 → 1mm 이하 1,756건 → 1~5mm 786건
- **계절성**: 6월·9월이 월 약 400만 건으로 가장 많고, 가장 더운 7~8월에는 오히려 감소. 너무 덥거나 추우면 이용이 줄어드는 비선형 관계 때문에 선형회귀 성능이 낮고 트리 모델이 크게 우수함

| 시간대별 패턴 | 월별 대여량과 기온 |
|---|---|
| ![](results/02_hourly.png) | ![](results/05_monthly.png) |

| 변수 중요도 | 상관계수 |
|---|---|
| ![](results/04_importance.png) | ![](results/01_corr.png) |

### 한계와 개선 방향
- 검증 구간이 늦가을~겨울이라 학습 구간(봄~여름 위주)과 계절 분포가 다름
- 직전 시간 대여량 같은 시차(lag) 변수, 미세먼지, 대여소·지역 단위 예측을 추가하면 개선 여지가 있음

## 5. 실행 방법
```bash
pip install -r requirements.txt

# (선택) 원본 CSV에서 시간별 집계부터 다시 하려면: 열린데이터광장에서 2025년 월별 CSV를 raw_data/에 두고
python src/aggregate_hourly.py raw_data data/hourly_counts_2025.csv

# 모델 학습 및 결과 저장 (그래프, CSV가 results/에 생성)
python src/model.py data/hourly_counts_2025.csv data/asos_seoul_108_hourly_2025.csv results
```

## 6. 폴더 구조
```
├── README.md
├── requirements.txt
├── .gitignore            # 원본 대용량 CSV 제외
├── src/
│   ├── aggregate_hourly.py   # 월별 대여이력 → 시간별 대여 건수
│   └── model.py              # 날씨 결합, EDA, 모델 학습·평가, 그래프
├── data/
│   ├── hourly_counts_2025.csv
│   └── asos_seoul_108_hourly_2025.csv
└── results/                  # 그래프(PNG)와 지표(CSV)
```

## 사용 기술
Python, pandas, NumPy, scikit-learn, matplotlib
