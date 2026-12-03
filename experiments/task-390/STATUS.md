# SmolVLA 자율 실패 복구 · 라운드 1

갱신: 2026-11-28T03:17:16+09:00. 학습용 Isaac 시뮬레이션만 실행. 사람 조작 없음.

새 자율 수집: **50 / 50**. 원 과업 성공 21, 실패 29. 물리 재생으로 완결된 새 교정 시도: 31개(성공 17개).
마지막 별도 계보 감사의 누적 성공 교정 수: **26** (기존 9개 포함), 성공 교정 행동 9,858개. 실제 관절 표적/상태/3대 카메라 기록으로 독립 검사.

|과업|새 자율 성공/완료|재생에서 새 성공/실제 개입|
|---|---:|---:|
|T1|3/5|2/2|
|T2|1/5|3/3|
|T3|0/5|4/6|
|T4|2/5|0/1|
|T5|4/5|0/0|
|T6|4/5|0/0|
|T7|1/5|2/2|
|T8|4/5|1/1|
|T9|1/5|1/1|
|T10|1/5|4/4|

별도 케첩 T3/4022 재시도: 실측 접근 조건이 맞지 않아 손을 닫지 않고 원래 760-step 제한에 도달. 수집기의 최종 매니페스트가 누락되어 별도 격리, 학습·성공 집계에서 제외.

**학습·판정**
- 고정 기준 모델: 750회, 실제 시범 표본 12,000개. 재로드한 50×16 행동은 저장 전과 동일.
- 먼저 봉인한 784개 궤적의 중간 재학습: 가치 예측 오차 0.0771 (상수 기준 0.1698). SmolVLA 250회, 성공 교정 구간 216회 샘플링. [중간 모델](interim-full-parents/actor-probe-ready/deploy/pretrained_model/)은 선택/성능평가용이 아니다.
- 전체 누적 가치모델: OOF macro MAE 0.0774, 기준 0.1692, gate=True
- 새 교정 포함 전문 정책: 마지막 1500회 학습 완료
- 도움 없는 정책 평가: screen={'B0': 23, 'R1': 21, 'candidate': 17}
- screen 완료된 에피소드(모델별 40개): candidate 40, R1 40, B0 40. 단계 전체가 끝나기 전 성공률 비교는 보류.
- **승격하지 않음**: screen 사전 기준 미충족. [검증 기록](round-01/scientific-failure-screen.json)
- [최종 재학습 체크포인트](round-01/specialist-ready/deploy/pretrained_model/): 1,500회·배치 16. 실제 검증 교정 추출 1,176회 중 이번 새 복구 924회.
- 데이터 진행: `ACQUISITION_COMPLETE 2026-11-27T18:06:20+09:00`
- 학습·평가 감독: `2026-11-27T21:59:41+09:00 STOP code=10 line=1: inspect last receipt; no nomination or model overwrite implied`
- [다음 학습용 추가 수집](followup/RESULTS.md): 별도 감사된 새 복구 성공 3개/4시도, 교정 627행동. 새 평가 모델의 학습에는 들어가지 않았다. 최종 학습 모델로 훈련용 탐색 3/3개.
- [추가 복구를 반영한 학습 시험](followup/snapshots/appliances-three-audits/TRAINING-RESULTS.md): 250회. 원래 평가에는 참여하지 않는다.
- 후속 정식 학습용 행동 수집: 새 50개 중 50개 감사 완료(과업 묶음 단위).
- [다음 RECAP 반복](next-round/RUNBOOK.md): 2026-11-28T03:16:45+09:00 STOPPED code=10 line=1 (not a pass; inspect receipts)
- [최신 정책 R3의 별도 훈련 실패 복구](next-round/diagnostic/latest-drawer-recovery/RESULTS.md): 원본 180개 행동 그대로, 새 교정 187개로 원래 성공. 아직 다음 전체 훈련 또는 공식 자율 평가에 사용하지 않았다.
- 최신 정책에서 실제 복구한 훈련용 성공 사례: 23개 (학습·평가와 별도).
- 다음 라운드 모델의 학습·저장 검증 완료. 자율 평가와는 별도다.
- 다음 라운드 성능 게이트: [사전 기준 미충족](next-round/scientific-failure-development.json).
- [서랍 성공 복구](followup/T4-4025-autonomous-vs-restored.mp4)까지 추가해 10개 과업의 실제 성공 교정 확보. 이 마지막 사례는 기존 모델에 소급하지 않았다.

[시드 4020 케첩 실패와 복구 영상](media/T3-4020-failure-and-repair.mp4) · [사전등록](protocol.json). 교정 성공은 모델 자체의 성공률이 아니다.
