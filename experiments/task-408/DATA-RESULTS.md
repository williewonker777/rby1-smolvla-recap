# TASK-408 · 시범 100개 상한에서 RB-Y1 SmolVLA 개선

2026-12-09. **과업당 오라클 시범 50개로 100k step 학습한 O50-100k가 한 번의 공개 평가에서 76.2%를 달성했다.** 같은 서버·같은 seed에서 다시 잰 B0의 57.4%보다 **+18.8%p** 높았다. 사전 등록한 통과 기준(+5%p 이상, paired 95% 구간 하한 > 0)을 충족했다.

| 구간 | 짝 수 | O50-100k | 비교 기준 | 차이 (%p) | 과업 층화 paired 95% 구간 (%p) |
|---|---:|---:|---:|---:|---:|
| dev+devtail | 200 | 162/200 | O50-50k 139/200 | +11.5 | [+5.5, +17.5] |
| confirm | 500 | 404/500 | B0 290/500 | +22.8 | [+18.4, +27.2] |
| 공개 | 500 | **381/500** | **B0 287/500** | **+18.8** | **[+14.6, +22.8]** |

공개 500쌍에서 후보만 성공한 쌍은 117개, B0만 성공한 쌍은 23개였다(exact McNemar p = 2.33×10⁻¹⁶). 20개 모델×과업 단위의 시작·정상 종료가 각각 1회씩 기록됐다. 다른 PC의 B0 공개 결과(296–302회)는 이 표의 짝 비교에 섞지 않았다.

## 공개 과업별 성공 수 (각 50회)

| 과업 | O50-100k | B0 | 순증 |
|---|---:|---:|---:|
| T1 | 49 | 44 | +5 |
| T2 | 35 | 26 | +9 |
| T3 | 17 | 9 | +8 |
| T4 | 32 | 28 | +4 |
| T5 | 49 | 47 | +2 |
| T6 | 50 | 50 | 0 |
| T7 | 31 | 13 | +18 |
| T8 | 49 | 36 | +13 |
| T9 | 38 | 24 | +14 |
| T10 | 31 | 10 | +21 |

T10·T7·T9의 향상 폭이 가장 컸다. T3는 여전히 34%로 약하다. 개발용 200쌍에서 수업 실패 분류기로 파지 실패가 O50-50k의 35건에서 O50-100k의 15건으로 줄었지만, 이 변화만으로 오차의 원인을 확정할 수는 없다.

## 선택한 설정과 검증 범위

- LeRobot 0.4.3 SmolVLA, `lerobot/smolvla_base`, expert-only, 비전 인코더 고정. O50-100k는 FP32 가중치 갱신 실험군이 아닌 기존 BF16 레시피다.
- `RBY1-T1-T10-ORACLE500-VIEW`: T1–T10마다 **기존 오라클 50개**, 합계 **500개·188,466 프레임**. 전처리 시 유일한 원본 에피소드 500개를 확인했다. 자율 rollout·교정·새 오라클은 최종 모델 학습에 넣지 않았다.
- `seed=1000`, `batch_size=16`, `steps=100000`, `policy.optimizer_lr=1e-4`, `policy.scheduler_decay_steps=100000`. 100k 완료 체크포인트를 썼고 중간 체크포인트에서 공개 결과로 재선택하지 않았다.
- 수업의 장면·카메라·로봇·`success_original`·평가 스크립트·과업별 horizon을 고정했다. 15 fps, chunk 50, 실행 `n_action_steps=50`. confirm은 과업당 720000–720049, 공개는 수업 stock 100000–100049.
- O50-100k 대 O50-50k는 같은 O50 자료와 학습 seed에서 step과 스케줄 길이를 늘린 비교다. 최종 100k를 독립 학습 시드에서 재학습한 결과는 없다. 공개 결과는 이 동결 체크포인트에 대한 검증이다.

FP32-50k는 dev20에서 150/200으로 BF16-50k(139/200)보다 +5.5%p였으나 95% 구간에 0이 포함됐고, 기존 O50-100k(162/200)에는 미치지 못했다. FP32-100k는 dev 앞 10에서 81/100 대 77/100으로, devtail 기준 82/100을 넘지 못했다. 두 FP32 실험 모두 공개 모델을 바꾸지 않았다.

## 근거와 회수

O50-100k `model.safetensors` SHA256: `5a75f2973ffedd734cd42f7e51d4d52c4769138d1f6066d26ab8107b1cd2c741`. 원본 B0 SHA256: `8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3`. 선택 체크포인트의 모델·설정·전후처리 등 7개 파일, 데이터 manifest, confirm/public 원본 JSON 각 40개 및 공개 영상 6개를 별도 로컬 증거에 회수·SHA 검증했다. **이 저장소에는 가중치, 학습 데이터, 영상, 실행 로그를 넣지 않는다.**

- [통계와 seed 감사](STATS-AUDIT.md)
- [원 TASK와 회차별 기록](https://github.com/williewonker777/agent-workflow/blob/4f64ada6f5c2f2c1adc8e7cb8488d055fd158b30/shared/tasks/active/TASK-408-rby1-smolvla-100cap-success.md)
- 개발 분석: [방법 검토](https://github.com/williewonker777/agent-workflow/blob/4f64ada6f5c2f2c1adc8e7cb8488d055fd158b30/shared/research/TASK-408-methods-review.md) · [파지 진단](https://github.com/williewonker777/agent-workflow/blob/4f64ada6f5c2f2c1adc8e7cb8488d055fd158b30/shared/research/TASK-408-grasp-direction-audit.md) · [정밀도 개선 근거](https://github.com/williewonker777/agent-workflow/blob/4f64ada6f5c2f2c1adc8e7cb8488d055fd158b30/shared/research/TASK-408-precision-levers.md)
