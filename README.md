# RB-Y1 SmolVLA T1–T10 · 팀 프로젝트

**연구 질문:** 오라클 시범으로 학습한 SmolVLA는 왜 파지에 실패하는가? 시범 수를 늘리지 않고도 그 실패를 줄일 수 있는가?

> **팀 최종 모델: `O50-200k-FP32`**. 수업 공개 seed 500회에서 **451/500 (90.2% ± 10.8%p)**로 세 팀원의 공개 500회 보고 결과 중 가장 높았다. 같은 서버의 기준선 **287/500 (57.4%)**보다 **+32.8%p**였다. 팀 제출은 과업별 모델을 섞지 않은 **단일 정책**이며, 비교를 위해 새로 학습하거나 평가하지 않았다.

| 제출 항목 | 파일 |
|---|---|
| 최종 가중치 하나 | [pretrained_model (Git LFS)](experiments/task-408/submission/pretrained_model/) · [SHA256](experiments/task-408/submission/checkpoint.sha256) |
| 평가 명령 | [EVAL-COMMAND.txt](experiments/task-408/submission/EVAL-COMMAND.txt) |
| 재현과 집계 | [제출 패키지](experiments/task-408/submission/) · [공개 500쌍](experiments/task-408/submission/public-pairs.csv) · [평가 VRAM](experiments/task-408/submission/vram-measurement.json) |
| 발표 준비 | [아래 10분 슬라이드 구성](#10분-발표-구성) · [이전 상세 실험 기록: TASK-390/406/408](RESEARCH-HISTORY.md) |

## 1. 팀원 공식 결과 비교와 최종 선택

**비교에 넣은 점수:** 각 팀원이 README에 보고한 수업 공개 seed `100000–100049`, T1–T10 각각 50회. 250회 탐색 결과나 다른 보류 seed 결과는 이 표에 넣지 않았다. ±는 보고된 과업별 성공 횟수로 계산한 **10개 과업 성공률의 표본 표준편차(ddof=1)**다.

| 연구·후보 | 각자의 기준선 /500 | 공개 성공 /500 | 평균 ± 과업 간 SD | 각자 기준 대비 | 시범 / 과업 | 학습 |
|---|---:|---:|---:|---:|---:|---|
| **[williewonker777 · O50-200k-FP32](experiments/task-408/submission/)** | 287 (57.4%) | **451** | **90.2% ± 10.8%p** | **+32.8%p** | **50** | 200k · 학습 가중치 FP32 |
| [Stick-0 · 시연 경로 개선·과업 균등 추출](https://github.com/Stick-0/rby1-vla-study/blob/main/README.md) | 274 (54.8%) | 438 | 87.6% ± 14.1%p | +32.8%p | 100 | 150k |
| [LimDaeKyung · 선택적 상태 드롭아웃·측면 파지·증강](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10/blob/main/README.md) | 301 (60.2%) | 432 | 86.4% ± 14.8%p | +26.2%p | 100 | 100k |

Stick-0 README의 13.4104%p는 모집단 SD이고, LimDaeKyung README에 표기된 ±3.0%는 위 과업 간 SD와 구분했다. 최종 후보는 다른 두 후보보다 **+2.6%p, +3.8%p** 높았지만, 서로 다른 수집·학습·실행 기록의 **관측 점수 차이**이며 방법 간 통계적 우위를 뜻하지 않는다. 각 후보의 기준선은 그 팀원의 재현 결과다. `O50-200k-FP32`의 **91.8%**, LimDaeKyung 최종 모델의 **93.2%**는 각각 내부 보류 seed 결과로, 수업 공개 점수나 조교 비공개 점수가 아니다.

| 최종 후보의 과업별 성공 /50 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **O50-200k-FP32** | 48 | 46 | 33 | 49 | 49 | 50 | 43 | 48 | 46 | 39 |
| Stick-0 150k | 49 | 47 | 46 | 38 | 48 | 50 | 33 | 49 | 31 | 47 |
| LimDaeKyung 실험 11 | 47 | 44 | 42 | 48 | 50 | 50 | 30 | 45 | 30 | 46 |

**판정 근거:** 제출 모델은 공개 500회 합계가 가장 높고 시범도 **500개**만 사용했다. 반면 T3와 T10에서는 다른 후보가 더 높은 횟수를 보고했다. 최종 모델의 가장 약한 T3(33/50)는 측면 파지 시범의 후속 검증이 필요한 과업이다. 이 표를 보고 과업별로 가중치를 교체하거나 합치지 않았다.

## 2. Baseline 재현과 실패 진단

수업 매뉴얼의 **오라클 시범 수집 → LeRobot 데이터 변환·검증 → SmolVLA BC 25k 학습 → 평가**를 기준으로 했다. B0는 `lerobot/smolvla_base`, 시범 50개/과업, 학습 seed 1000, batch 16, 최종 체크포인트다. 장면·자기충돌 로봇 asset·카메라 3대·15 fps·`success_original`·`eval_horizons.json`을 고정했다.

**핵심 실패는 정렬이 어긋난 파지다.** 같은 서버의 B0 실패 213회 중 파지가 **114회(53.5%)**로 가장 많았다. 개발 trace의 T7 예에서 그릇이 3 cm 이상 들리지 않았을 때 닫힘 위치의 평균 x 오프셋은 **+3.31 cm**, 들렸을 때는 **+0.18 cm**였다. Stick-0도 T3에서 케첩을 들지 못한 30건 중 29건의 손끝이 이후 운반 위치를 통과했다고 보고했다. LimDaeKyung은 빗나간 위치에서 그리퍼만 다시 여닫는 실패와 상태 입력 의존을 보고했다. 서로 다른 관찰은 파지 정렬을 공통 개선 대상으로 삼을 근거이지, 하나의 원인을 모두 증명한 것은 아니다. [Stick-0 실패 진단](https://github.com/Stick-0/rby1-vla-study#2-실패-진단-파지가-성립하지-않아도-운반을-이어간다) · [LimDaeKyung 실험 요약](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10#실험-보고서)

## 3. 가설, 통제 실험, 판정

**주가설:** 같은 오라클 시범을 더 충분히 학습하면 파지 위치·타이밍을 재현하는 데 도움이 된다. **예상 결과:** 자료·시작 가중치·학습 seed·batch·동결 범위를 유지하고 학습 예산을 늘렸을 때, 짝지은 개발 평가 성공이 늘어난다. 학습 예산에 맞춰 cosine 감쇠 길이도 변경했으므로 step 수의 단독 효과와 구분한다.

| 연구 | 바꾼 요인과 통제 | 결과 및 판정 |
|---|---|---|
| williewonker777 | 동일 O50·BF16, 학습 예산 50k → 100k | 개발 **139 → 162/200**, +11.5%p [95% 구간 +5.5, +17.5]. 학습 연장 가설을 지지 |
| williewonker777 | 동일 O50·200k, BF16 → FP32 master만 변경 | 개발 168 → 175/200, +3.5%p [−2.0, +9.0]. FP32 단독 이득은 미확증. 최종 조합의 이득을 여기에 귀속하지 않음 |
| Stick-0 | 기존 정책 고정, 실행 길이 50 → 10 | 126 → 125/250. 더 자주 추론하는 것만으로는 개선을 확인하지 못함 |
| Stick-0 | 교체한 같은 데이터·균등 추출, 25k → 100k | 138 → 213/250. 25k는 사후에 추가한 대조군. 별도 1,000개·150k 확장의 추가 이득은 공통 250회에서 미확증(`p=0.4408`) |
| LimDaeKyung | 기준 설정에 전체 상태 드롭아웃만 추가 | 공개 60.2% → 58.2%. 파지와 고정 설비 과업의 반응이 달라 전체 드롭아웃은 채택하지 않음 |
| LimDaeKyung | 접근 구간만 상태 드롭아웃 | 공개 61.8%(`p=0.51`, 전체 이득 미확증). 목표 파지 과업에서 개선 근거가 있었으나, 최종 86.4%에는 데이터·증강·학습량 변경도 함께 들어감 |

O50-200k-FP32 조합은 별도 확인 블록에서 채택한 다음 **같은 가중치를 고정**해 수업 공개 평가를 했다. 같은 서버·과업·공개 seed의 짝 비교에서 B0 대비 **+32.8%p [95% +28.6, +37.0]**, O50-100k 대비 **+14.0%p [+10.2, +17.8]**였다. 이 구간은 과업 층화 paired bootstrap이며 위 표의 과업 간 SD와 다른 값이다. [최종 실험서](experiments/task-408/submission/README.md#연구-질문과-통제-실험) · [Stick-0 제어·학습 대조](https://github.com/Stick-0/rby1-vla-study/blob/main/README.md) · [LimDaeKyung 정식 실험](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10/blob/main/README.md)

## 4. 최종 결과 해석: 실패 단계와 영상

동일한 `failure_analysis.py`로 각 정책의 **공개 500회**에서 실패를 같은 다섯 단계로 나눴다. 사후 분류는 공식 성공 판정을 바꾸지 않는다.

| 실패 단계 | B0 | O50-200k-FP32 | 변화 |
|---|---:|---:|---:|
| 접근 | 1 | 3 | +2 |
| **파지** | **114** | **20** | **−94** |
| 운반 | 31 | 17 | −14 |
| 배치·조작 | 66 | 4 | −62 |
| 시간 초과 | 1 | 5 | +4 |
| **합계** | **213** | **49** | **−164** |

파지 실패는 전체 시도의 **22.8% → 4.0%**로 줄었고 배치 실패도 줄었다. 학습 연장과 FP32가 성공률을 높인 과정의 인과를 실패 분류만으로 확정할 수는 없다. 단일 학습 seed, 서로 다른 팀원 환경, T3 잔여 실패가 한계다.

**발표 영상:** 같은 T10·seed 100000의 [B0 실패](experiments/task-408/submission/media/T10-B0-failure-100000.mp4) → [최종본 성공](experiments/task-408/submission/media/T10-O50-200k-FP32-success-100000.mp4). [남은 T3 실패](experiments/task-408/submission/media/T3-O50-200k-FP32-failure-100003.mp4)는 한계 설명에 쓴다. 영상은 사례이고 성공률 증거는 [500쌍 집계](experiments/task-408/submission/public-pairs.csv)다.

## 5. 최종 설정·자원·수업 조건

| 항목 | 최종 제출본 |
|---|---|
| 가중치 | `lerobot/smolvla_base`에서 시작한 LeRobot 0.4.3 SmolVLA. 동결 VLM·학습 대상만 FP32, 200,000 step의 마지막 체크포인트 |
| 데이터·누수 방지 | 오라클 성공 시범 **50개/과업, 500개, 188,466프레임**, 실제 수집 seed **0–54**, 학습 seed **1000**. 공개 평가 시범 및 추가 DART 없음. [시범 원장](experiments/task-408/submission/oracle-seeds.json) |
| 학습 설정 | batch 16, AdamW, LR `1e-4`, warmup 1k, cosine decay 200k. [train_config.json](experiments/task-408/submission/pretrained_model/train_config.json) |
| 학습 시간·VRAM | **19시간 39분 10초**, 16 GB급 RTX 5080, PyTorch allocator 상한 7.5 GiB, reserved 최대 **6.94 GiB**. 원 실행의 학습 `nvidia-smi` 피크 기록은 없으며 이 값을 대신 쓰지 않음 |
| 공개 평가 VRAM | 16 GB급 RTX 5080에서 `nvidia-smi` 최대 **5,537 MiB (5.41 GiB)**, 100 ms 표본. [측정 근거](experiments/task-408/submission/vram-measurement.json) |
| 평가·추론 | 수업 환경 그대로, chunk 50 · 실행 `--n-action-steps 50`. 공개 자체 평가 500회 완료, 조교 비공개 평가는 팀이 실행하지 않음 |
| 배포 | Git LFS의 **pretrained_model 1개**만 사용. `training_state` 및 대안 가중치 미포함 |

자원 비교를 발표할 때는 **서로 다른 장비·측정 방식**을 함께 밝힌다. [Stick-0 README](https://github.com/Stick-0/rby1-vla-study/blob/main/README.md)는 150k 학습 **9시간 8분 42초**, 학습/평가 `nvidia-smi` **6,714 / 5,760 MiB**(10초 표본)를 보고했다. [LimDaeKyung README](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10/blob/main/README.md)는 100k 학습 **약 24시간 20분**, 최대 VRAM **6.37 GB**를 보고했다. 이 수치를 최종 제출 모델의 실측으로 대체하지 않는다.

## 6. 재현 순서: 데이터 → 학습 → 평가

수업의 `lightwheel_rby1_transfer` 매뉴얼과 `lerobot-arena` 환경을 사용한다. 학습 코드는 수업 트리를 수정하지 않고 FP32 실행기로 감싼다. 원본 데이터가 있는 경우 [상세 재현 절차](experiments/task-408/submission/README.md#재현-순서-데이터--학습--평가)의 `MIXED_ROOT` 경로를 쓸 수 있다.

```bash
conda activate lerobot-arena
export COURSE_DIR="$HOME/lightwheel_rby1_transfer"
export REPO_DIR="$HOME/rby1-smolvla-recap"
export DATA_DIR="$HOME/vla-submit/data"
S="$REPO_DIR/experiments/task-408/submission"

# 1. 시범 50개/과업 수집 → 검증 → 원 영상 보존 view
bash "$S/prepare-data.sh"

# 2. 한 개의 200k 최종 모델 학습
RUN_DIR="$HOME/vla-submit/runs/O50-200k-FP32" bash "$S/train.sh" 200000 fp32

# 3. 1·2단계를 다시 하지 않고도 제출 가중치 평가 가능
git -C "$REPO_DIR" lfs pull --include="experiments/task-408/submission/pretrained_model/model.safetensors"
EVAL_OUTPUT_DIR="$HOME/vla-submit/eval/O50-200k-FP32" bash "$S/EVAL-COMMAND.txt"
```

[평가 명령](experiments/task-408/submission/EVAL-COMMAND.txt)은 최종 `pretrained_model/`의 해시를 검증한 후 수업 `eval_smolvla.sh`에 `--policy-path`, `--episodes 50`, `--n-action-steps 50`을 넘긴다. 자체 검증은 기본 공개 seed를 쓰며, 조교 평가에서는 조교가 제공한 seed 폴더만 `EVAL_SEEDS_DIR`로 지정한다.

| 팀원 기여 (GitHub 계정) | 코드·설정과 결과 출처 |
|---|---|
| **williewonker777**: 파지 단계 분석, 저자료 학습량·정밀도 대조, 최종 모델의 공개 짝 검증 및 제출 패키지 | [수집·학습·평가 코드와 설정](experiments/task-408/submission/) |
| **Stick-0**: 빈손 운반 분석, 파지·서랍 시연 개선, 과업 균등 추출 및 데이터 확장 비교 | [재현 순서](https://github.com/Stick-0/rby1-vla-study/blob/main/docs/REPRODUCE.md) · [학습 코드](https://github.com/Stick-0/rby1-vla-study/blob/main/artifacts/results/expanded1000_balanced150k/source/vla/train_expanded1000.py) · [150k 공식 요약](https://github.com/Stick-0/rby1-vla-study/blob/main/README.md) |
| **LimDaeKyung**: 영상·상태 교차 진단, 접근 구간 상태 드롭아웃, 옆 잡기 시범과 증강 | [수업 overlay와 실행 스크립트](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10/tree/main/lightwheel_rby1_transfer/vla_lab/final) · [실험 11 및 평가 절차](https://github.com/LimDaeKyung/RBY1_SmolVLA_T1-T10/blob/main/README.md) |

팀원 실험 결과는 원본 README를 인용해 통합했다. 다른 저장소의 가중치나 optimizer 상태는 이 저장소에 복제하지 않았다.

## 10분 발표 구성

| 장 / 시간 | 발표할 문장 | 슬라이드에 넣을 근거 |
|---|---|---|
| 1 · **0:35** | “시범을 추가하지 않고 공개 성공률을 57.4%에서 90.2%로 높였습니다.” | 연구 질문, RB-Y1/T1–T10, +32.8%p |
| 2 · **0:55** | “먼저 수업의 25k 기준선을 재현하고 평가 조건을 그대로 뒀습니다.” | 오라클 50/과업, 수집→학습→평가, B0 287/500, 공개 seed |
| 3 · **1:15** | “가장 잦은 실패는 파지였고, 물체를 놓친 뒤에도 운반이 이어졌습니다.” | B0 파지 114/213, T7 오프셋 예, 팀원 진단 사례 |
| 4 · **1:25** | “자료를 고정한 학습 연장과 정밀도 변경을 각각 시험했습니다.” | 139→162/200, 미확증 FP32 단독 및 재계획 대조; 감쇠 길이도 바뀐 한계 |
| 5 · **1:15** | “세 접근 모두 자기 기준선보다 올랐지만, 공개 500회 최고는 단일 O50-200k-FP32였습니다.” | 공식 후보 비교 표, 500 대 1,000개, 별도 seed 점수 제외 |
| 6 · **1:10** | “같은 서버에서 B0와 짝지어 비교하니 +32.8%p였습니다.” | 공개 성공률 평균±과업 SD, paired 95% 구간, 과업별 성공 표 |
| 7 · **1:25** | “파지 실패가 114→20으로 줄었습니다. 영상은 같은 배치의 사례입니다.” | 실패 단계 표, T10 실패·성공 2편(필요하면 3배속), T3 잔여 실패 |
| 8 · **1:25** | “최종 학습 비용과 근거가 빠진 부분까지 공개합니다.” | 시범 500개, 19시간 39분, 평가 VRAM 5,537 MiB, 학습 실측 누락·반복 seed 한계, 팀원별 기여 |
| 9 · **0:35** | “과업을 직접 진단해 같은 자료에서 개선했고, 남은 약점은 T3입니다.” | 최종 모델·평가 명령 링크, 결론 한 문장 |
| **합계** | **10:00** | |

**채점 항목별 근거:** 진단은 실패 단계와 실제 파지 위치로, 가설은 같은 시범의 학습 연장 예측으로, 설계는 단일 변경 대조로, 분석은 공개 짝 비교·미확증 결과·한계로 보여 준다. 독창성은 복잡한 모델을 더하는 대신, 이 로봇의 빈손 운반과 파지 오차에서 실험을 시작했다는 점이다.

**LMS 제출:** GitHub 링크·[평가 명령 TXT](experiments/task-408/submission/EVAL-COMMAND.txt)·발표 PPTX를 팀 대표가 제출한다. 마감 **12월 15일 23:59**, 발표 **12월 17일**. 발표 파일에 넣을 실제 팀명·발표자는 팀에서 확인한다.
