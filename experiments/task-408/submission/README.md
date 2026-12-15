# 수업 제출본 · RB-Y1 SmolVLA T1–T10

**최종 정책: O50-200k-FP32 단일 모델.** 과업당 오라클 **50개**로 학습했다. 수업 공개 seed **100000–100049**의 500회에서 **451/500 (90.2%)**에 성공했다. 같은 환경의 수업 기준선 B0는 **287/500 (57.4%)**이며, 차이는 **+32.8%p**, 과업 층화 paired bootstrap 95% 구간은 **[+28.6, +37.0]%p**다.

| 제출 항목 | 파일 |
|---|---|
| 최종 가중치 1개 | [pretrained_model/](pretrained_model/) · [SHA256](checkpoint.sha256). Git LFS의 모델 1개, optimizer 등 training_state는 제외 |
| 조교 실행 명령 | [EVAL-COMMAND.txt](EVAL-COMMAND.txt) |
| 10분 발표 | [RB-Y1-SmolVLA.pptx](RB-Y1-SmolVLA.pptx) · [발표 진행표](TALK.md) · 33장 중 27장 발표, 대본 9분 38초 |
| 코드·설정 | [재현 순서](#재현-순서-데이터--학습--평가) · [시범 seed와 원본 인덱스](oracle-seeds.json) · [학습 config](pretrained_model/train_config.json) · [FP32 실행기](tools/t408_train_fp32.py) |
| 결과·근거 | [공개 500쌍](public-pairs.csv) · [집계](results.json) · [VRAM 측정](vram-measurement.json) · [비교 영상](media/) |

## 연구 질문과 통제 실험

**진단.** 매뉴얼대로 오라클 50개/과업에 BC 25k를 적용한 B0는 같은 서버의 공개 평가에서 213회 실패했다. 수업의 `failure_analysis.py`로 실패 trace를 분류하니 그중 **114회(53.5%)가 파지**였다. 개발 trace 예에서 T7 그릇의 닫힘 시점 평균 TCP x 오프셋은 3 cm 미만 리프트 집단 **+3.31 cm**(n=52), 3 cm 이상 집단 **+0.18 cm**(n=69)였다. 근사 파지점에 대한 관찰이며 접촉 센서나 인과 증명이 아니다.

**가설.** 주어진 시범에서 파지 위치·타이밍을 충분히 학습할 정도로 학습 예산을 늘리면 성공률이 오른다. 학습 대상 가중치의 FP32 저장·갱신은 BF16 반올림으로 사라지는 작은 갱신을 보존할 수 있다는 보조 가설로 실험했다.

모든 통제군은 같은 O50 view, `lerobot/smolvla_base`, seed 1000, batch 16, 최대 LR, 동결 범위, **각 arm의 최종 step 사용**을 유지했다. 학습량을 늘리는 비교에서는 cosine 감쇠 길이도 함께 늘렸다(두 효과는 미분리). 정밀도 비교에서는 step과 스케줄을 그대로 두었다.

| 한 번에 바꾼 요인 | 동일 seed 비교 | 결과 (과업 층화 95% 구간) |
|---|---|---|
| 학습량 25k → 50k (BF16) | 개발 200쌍 | 108 → 139, **+15.5%p** [+9.0, +22.0] |
| 학습량 50k → 100k (BF16) | 개발 200쌍 | 139 → 162, **+11.5%p** [+5.5, +17.5] |
| 학습량 100k → 200k (BF16) | 개발 200쌍 | 162 → 168, +3.0%p [−2.0, +8.0], 이득 미확증 |
| 정밀도 BF16 → FP32 master (100k 고정) | 별도 확인 300쌍 | 242 → 249, +2.3%p [−2.0, +6.7], 이득 미확증 |
| 정밀도 BF16 → FP32 master (200k 고정) | 개발 200쌍 | 168 → 175, +3.5%p [−2.0, +9.0], 이득 미확증 |

**최종 조합 확인.** 200k·FP32 조합은 수업 공개 seed와 별개인 내부 confirm4 `780000–780049`에서 **459/500(91.8%)**, O50-100k **387/500(77.4%)**보다 **+14.4%p [+10.8, +18.0]**였다. 두 변경을 결합한 레시피의 효과이며 FP32 하나에 귀속하지 않았다. 200k 가중치는 그 확인 단계에서 고정했고, 다음 공개 평가는 그 가중치의 과제 자체 검증이다. 팀은 조교 비공개 seed를 실행하지 않았다.

## 수업 공개 자체 검증

같은 (과업, seed) 500쌍을 비교했다. 장면·카메라 3대·자기충돌 로봇 asset·15fps·`success_original`·최대 step·평가 스크립트를 유지했다. chunk 50을 50 step 실행한다.

| 정책 | 성공/500 | 성공률 평균 ± 과업 간 표본 SD |
|---|---:|---:|
| B0 | 287/500 | 57.4 ± 30.5% |
| O50-100k | 381/500 | 76.2 ± 22.0% |
| **O50-200k-FP32** | 451/500 | 90.2 ± 10.8% |

±는 50회씩 평가한 **10개 과업별 성공률의 표본 표준편차**다. 학습 반복 편차나 신뢰구간은 아니다. 최종본 vs B0는 제출본만 성공 177쌍/B0만 성공 13쌍, **+32.8%p [+28.6, +37.0]**다. 최종본 vs O50-100k는 **+14.0%p [+10.2, +17.8]**다. 구간은 과업마다 짝 seed를 10,000회 재표집(seed 0)했다.

| 성공/50 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 44 | 26 | 9 | 28 | 47 | 50 | 13 | 36 | 24 | 10 |
| O50-100k | 49 | 35 | 17 | 32 | 49 | 50 | 31 | 49 | 38 | 31 |
| **O50-200k-FP32** | 48 | 46 | 33 | 49 | 49 | 50 | 43 | 48 | 46 | 39 |

| 실패 단계 | 접근 | 파지 | 운반 | 배치·조작 | 시간 초과 | 기타 | 합계 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1 | 114 | 31 | 66 | 1 | 0 | 213 |
| O50-100k | 3 | 62 | 28 | 26 | 0 | 0 | 119 |
| **O50-200k-FP32** | 3 | 20 | 17 | 4 | 5 | 0 | 49 |

실패 단계는 동일 수업 휴리스틱을 각 실패 trace에 적용했다. 분포 변화는 결과이며 학습량·정밀도 변화가 파지 오차만을 직접 고쳤다는 증거가 아니다. 가장 낮은 성공 과업은 **T3 33/50**다. 과업 일반화와 학습 반복 seed 분산은 추가 검증 대상이다.

[B0 T10 실패 (seed 100000)](media/T10-B0-failure-100000.mp4) · [O50-200k-FP32 T10 성공 (seed 100000)](media/T10-O50-200k-FP32-success-100000.mp4) · [O50-200k-FP32 T3 실패 (seed 100003)](media/T3-O50-200k-FP32-failure-100003.mp4)

## 최종 설정과 자원

| 항목 | O50-200k-FP32 |
|---|---|
| 모델 | LeRobot 0.4.3, `lerobot/smolvla_base`에서 시작, SmolVLM2-500M-Video-Instruct 백본 |
| 데이터 | 수업 오라클 성공 첫 시도 **50개/과업, 500개·188,466프레임**, 실제 수집 seed **0–54**. 학습에 사용한 DART·교정·반사·공개 평가 seed 시범 없음 |
| 학습 범위 | vision·connector·VLM 동결. action expert 및 기존 state/action/time projection 학습. optimizer 전에 학습 텐서 **155개(99,880,992 원소)**를 전부 FP32로 맞춤. 동결 파라미터는 원 dtype 유지 |
| 학습 | batch 16, seed 1000, 200,000 step, worker 2, 20,000 step마다 저장, **최종 step만 선택**. 증강·LoRA·RTC·가중치 평균 없음 |
| Optimizer | AdamW LR `1e-4`, warmup 1k, cosine decay 200k, min LR `2.5e-6`, β=(0.9, 0.95), ε=`1e-8`, weight decay `1e-10`, grad clip `10` |
| 추론 | course 기본 평가 경로, 저장된 mean/std, resize/pad 512², 상태·행동 16차원, flow 적분 10 step, chunk 50 / 실행 50 |
| 학습 시간 | 원 체크포인트 **19시간 39분 10초** |

### GPU 메모리 최댓값 · RTX 5080

| 측정 대상 | 지표 | 최댓값 |
|---|---|---:|
| **제출 모델 학습** | PyTorch 최대 예약량 (`max_memory_reserved`) | **6.94 GiB** |
| **제출 모델 평가** | `nvidia-smi` GPU 전체 사용량 (`memory.used`) | **5,537 MiB (5.41 GiB)** |

제출 모델은 오라클 시범 500개로 학습했다. 학습 중 `nvidia-smi` 최댓값은 기록하지 않았다. 공개 평가 500회에서는 GPU 두 장의 사용량을 100 ms 간격으로 기록하고, 세 구간의 표본 254,410개 중 GPU 한 장의 최댓값을 보고했다.

**참고: 혼합 시범 893개로 학습한 모델.** `nvidia-smi` 표본 112,188개에서 GPU 전체 최대는 **9,885 MiB (9.65 GiB)**, 학습 프로세스만 집계한 최대는 **7,438 MiB (7.26 GiB)**였다. GPU 기종(RTX 5080), 배치 크기(16), 학습 스텝(20만), seed(1000), 학습 가중치 정밀도(FP32)는 제출 모델과 동일하다. 시범 구성과 학습 텐서 수(156개 대 155개)는 다르다. [측정 구간·표본 수·로그 해시](vram-measurement.json)

`model.safetensors`는 **1,099,927,592 bytes**, SHA256 `22656da5be13ddf09db5df56bdc4fbf86eb2a257b934a0b5cb9f1ecd5503ad5e`다. config·전후처리·정규화 통계를 포함한 평가용 여섯 파일은 공개 평가 파일과 동일하다. 일곱 번째 `train_config.json`은 기기별 데이터·출력 경로 두 곳만 상대경로로 정리했다. [CPU 추론 검사](eval-load-check.json)로 저장된 전후처리를 거친 `select_action` 출력이 유한한 `[1,16]`임을 별도로 확인했다.

## 재현 순서: 데이터 → 학습 → 평가

수업 `lightwheel_rby1_transfer`의 매뉴얼대로 Isaac·RB-Y1 자기충돌 자산·카메라와 `lerobot-arena` 환경을 준비한다. 평가의 수업 checkout은 `6e869d5c95341c740e38fa8bebcc658bfaa6c64f`, 자기충돌 RB-Y1 자산은 `146bec3b6530df919bcda1b0e8a646fcbe6766bf`였다. LeRobot 0.4.3 그리고 시작 SmolVLA·SmolVLM/tokenizer의 로컬 캐시가 필요하다. 장면·카메라·판정·horizon·평가 스크립트에는 변경이 없다.

```bash
conda activate lerobot-arena
export COURSE_DIR="$HOME/lightwheel_rby1_transfer"
export REPO_DIR="$HOME/rby1-smolvla-recap"
export DATA_DIR="$HOME/vla-submit/data"
S="$REPO_DIR/experiments/task-408/submission"

# 1. 수업 수집기 → export --validate → 무재인코딩 view.
bash "$S/prepare-data.sh"

# 2. 새 출력에 같은 데이터로 대조군/최종 정책 학습.
RUN_DIR="$HOME/vla-submit/runs/O50-100k" bash "$S/train.sh" 100000 bf16
RUN_DIR="$HOME/vla-submit/runs/O50-200k" bash "$S/train.sh" 200000 bf16
RUN_DIR="$HOME/vla-submit/runs/O50-200k-FP32" bash "$S/train.sh" 200000 fp32

# 3. 학습을 다시 하지 않아도 GitHub의 최종 가중치로 평가 가능.
git -C "$REPO_DIR" lfs pull --include="experiments/task-408/submission/pretrained_model/model.safetensors"
EVAL_OUTPUT_DIR="$HOME/vla-submit/eval/O50-200k-FP32" bash "$S/EVAL-COMMAND.txt"
python3 "$S/tools/summarize_public.py" "$S/public-pairs.csv"
```

- 원 `RBY1-T1-T10-MIXED` 보유 시 `MIXED_ROOT=/absolute/path/to/original-MIXED bash "$S/prepare-data.sh"`로 [등록된 500 인덱스](oracle-seeds.json)만 선택할 수 있다. 순서가 다른 MIXED에는 동일 인덱스를 사용하지 않는다. 무재인코딩 view는 원 영상·timestamp를 유지하므로 원본을 보존한다. 새 수집은 고정 seed·예산·학습 방법의 재현이며 재인코딩·GPU 환경 간 가중치 byte 일치를 보장하지 않는다.
- [평가 명령](EVAL-COMMAND.txt)은 지정된 `pretrained_model/`과 SHA를 확인한다. 조교는 자체 평가 때 `EVAL_SEEDS_DIR`에 공식 seed 폴더를 전달하면 된다.
- 수집·학습은 순서대로 한다. `tools/measure_vram.sh`는 빈 **물리 GPU**로 명령을 감싸 CSV를 저장한다. 예: `RUN_DIR="$HOME/vla-submit/runs/measurement" "$S/tools/measure_vram.sh" 0 train-vram.csv -- bash "$S/train.sh" 200000 fp32`. 평가도 같은 형식으로 새 출력에서 측정할 수 있다.
