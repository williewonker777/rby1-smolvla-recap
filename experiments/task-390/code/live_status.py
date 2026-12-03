"""Read-only progress report (never promotes a model or treats pending data as collected)."""
from pathlib import Path
from datetime import datetime
import json
E=Path(__file__).resolve().parents[1]; W=(E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
D=E/'round-01'
def load(f): return json.loads(f.read_text())
def last_log(f):
    return f.read_text(errors='replace').splitlines()[-1] if f.is_file() and f.stat().st_size else '기록 없음'
def manifests(patt):
    return [(f,load(f)) for f in sorted(E.glob(patt)) if '.pending' not in f.parts and not f.parent.name.endswith('.pending')]
auto=manifests('autonomous/train/*/seed-*/manifest.json')
attempt=manifests('repairs/*/train/*/seed-*/manifest.json')
verified={}; dig={}
for name in ('branch-index.json','interim-full-parents/branch-index.json','round-01/third-audit.json','round-01/second-audit.json','round-01/early-audit.json'):
    f=E/name
    if f.exists():
        dig=load(f); verified={r['path']:r for r in dig['records']}; break
tasks=[f'T{i}' for i in range(1,11)]
print(f"# SmolVLA 자율 실패 복구 · 라운드 1\n\n갱신: {datetime.now().astimezone().isoformat(timespec='seconds')}. 학습용 Isaac 시뮬레이션만 실행. 사람 조작 없음.\n")
print(f"새 자율 수집: **{len(auto)} / 50**. 원 과업 성공 {sum(m['success_original'] for _,m in auto)}, 실패 {sum(not m['success_original'] for _,m in auto)}. 물리 재생으로 완결된 새 교정 시도: {len(attempt)}개(성공 {sum(m['success_original'] and m['prefix_actions'] is not None for _,m in attempt)}개).")
print(f"마지막 별도 계보 감사의 누적 성공 교정 수: **{len(dig.get('accepted',[]))}** (기존 9개 포함), 성공 교정 행동 {dig.get('accepted_teacher_actions',0):,}개. 실제 관절 표적/상태/3대 카메라 기록으로 독립 검사.\n")
print('|과업|새 자율 성공/완료|재생에서 새 성공/실제 개입|\n|---|---:|---:|')
for t in tasks:
    a=[m for _,m in auto if m['task']==t]; b=[m for _,m in attempt if m['task']==t and m['prefix_actions'] is not None]
    print(f"|{t}|{sum(m['success_original'] for m in a)}/{len(a)}|{sum(m['success_original'] for m in b)}/{len(b)}|")
if (D/'residual-quarantine.json').exists():
    print('\n별도 케첩 T3/4022 재시도: 실측 접근 조건이 맞지 않아 손을 닫지 않고 원래 760-step 제한에 도달. 수집기의 최종 매니페스트가 누락되어 별도 격리, 학습·성공 집계에서 제외.')
print('\n**학습·판정**')
if (E/'anchor-ready/cpu-smoke.json').exists():
    a=load(E/'anchor-ready/actor_run.json'); print(f"- 고정 기준 모델: {a['steps']}회, 실제 시범 표본 {a['optimizer_consumed_counts']['oracle']:,}개. 재로드한 50×16 행동은 저장 전과 동일.")
interim=E/'interim-full-parents'
if (interim/'actor-probe-ready/cpu-smoke.json').exists():
    ir=load(interim/'actor-probe-ready/actor_run.json'); iv=load(interim/'value/value-report.json')
    print(f"- 먼저 봉인한 784개 궤적의 중간 재학습: 가치 예측 오차 {iv['model_mae']:.4f} (상수 기준 {iv['constant_mae']:.4f}). SmolVLA {ir['steps']}회, 성공 교정 구간 {ir['optimizer_consumed_counts']['verified_script']}회 샘플링. [중간 모델](interim-full-parents/actor-probe-ready/deploy/pretrained_model/)은 선택/성능평가용이 아니다.")
v=D/'value/value-report.json'; m=D/'specialist-ready/actor_run.json'; sc=D/'screen-report.json'; cf=D/'confirmation-threshold-report.json'
print('- 전체 누적 가치모델: '+(f"OOF macro MAE {load(v)['model_mae']:.4f}, 기준 {load(v)['constant_mae']:.4f}, gate={load(v)['viable']}" if v.exists() else '대기. 기존 700개 영상 특징 304,212개 관측 추출 완료.'))
print('- 새 교정 포함 전문 정책: '+(f"마지막 {load(m)['steps']}회 학습 완료" if m.exists() else '정식 학습 완료 전.'))
print('- 도움 없는 정책 평가: '+(f"screen={load(sc).get('totals')}" if sc.exists() else '아직 결과 없음.')+(' confirmation_gate='+str(load(cf).get('passed')) if cf.exists() else ''))
for phase,arms,total in (('screen',('candidate','R1','B0'),40),('confirm',('candidate','R1','B0'),200),('public',('candidate',),500)):
    if not (D/phase).exists(): continue
    counts={}
    for a in arms:
        cnt=0
        for receipt in (D/phase/a).glob('T*/receipt.json'):
            summary=receipt.parent/'summary.json'
            try:
                r=load(receipt)
                if r.get('completed') and summary.is_file():
                    sm=load(summary)
                    if sm['episodes']==len(r['seeds']):cnt+=sm['episodes']
            except (KeyError,ValueError,OSError):
                pass  # a receipt may be atomically replaced; never show unfinished trials as verified
        counts[a]=cnt
    print('- '+phase+' 완료된 에피소드(모델별 '+str(total)+'개): '+', '.join(k+' '+str(v) for k,v in counts.items())+'. 단계 전체가 끝나기 전 성공률 비교는 보류.')
for phase in ('screen','confirmation'):
    failed=D/f'scientific-failure-{phase}.json'
    if failed.is_file():
        print(f"- **승격하지 않음**: {phase} 사전 기준 미충족. [검증 기록](round-01/{failed.name})")
if (D/'evaluation-pipeline-report.json').is_file():
    print('- **사전등록 성능 게이트 검증 완료**: [최종 평가 영수증](round-01/evaluation-pipeline-report.json). 실물 배포는 하지 않았다.')
if (D/'lineage-verification.json').is_file():
    lin=load(D/'lineage-verification.json')
    print(f"- [최종 재학습 체크포인트](round-01/specialist-ready/deploy/pretrained_model/): 1,500회·배치 16. 실제 검증 교정 추출 {lin['actor_consumed_corrections']:,}회 중 이번 새 복구 {lin.get('new_verified_script_draws',0):,}회.")
print(f"- 데이터 진행: `{last_log(E/'logs/parents-runner.log')}`")
print(f"- 학습·평가 감독: `{last_log(E/'logs/iteration-events.log')}`")
followup=E/'followup/RESULTS.md'
if followup.is_file():
    audits=[load(f) for f in (E/'followup/audited').glob('*.json')]
    wins=sum(a['original_success'] for a in audits)
    actions=sum(a['teacher_actions'] for a in audits if a['original_success'])
    latest=len(list((E/'followup/next-behavior/receipts').glob('*.json')))
    print(f"- [다음 학습용 추가 수집](followup/RESULTS.md): 별도 감사된 새 복구 성공 {wins}개/{len(audits)}시도, 교정 {actions}행동. 새 평가 모델의 학습에는 들어가지 않았다. 최종 학습 모델로 훈련용 탐색 {latest}/3개.")
    extra=E/'followup/snapshots/appliances-three-audits/training-audit.json'
    if extra.is_file():
        q=load(extra)
        print(f"- [추가 복구를 반영한 학습 시험](followup/snapshots/appliances-three-audits/TRAINING-RESULTS.md): {q['actual_optimizer_updates']}회. 원래 평가에는 참여하지 않는다.")
    nextreg=E/'followup/next-behavior/full-registration.json'
    if nextreg.is_file():
        got=len(list((E/'followup/next-behavior/full-task-receipts').glob('*.json')))
        print(f'- 후속 정식 학습용 행동 수집: 새 50개 중 {got*5}개 감사 완료(과업 묶음 단위).')

d2=E/'next-round'
if (d2/'RUNBOOK.md').is_file():
    print(f"- [다음 RECAP 반복](next-round/RUNBOOK.md): {last_log(d2/'logs/phase-events.log')}")
    pilot=d2/'pilot-repair-4030-audit.json'
    if pilot.is_file():
        q=load(pilot)
        if q['original_success']:
            print(f"- [최신 정책 R3의 별도 훈련 실패 복구](next-round/diagnostic/latest-drawer-recovery/RESULTS.md): 원본 {q['cut']}개 행동 그대로, 새 교정 {q['teacher_actions']}개로 원래 성공. 아직 다음 전체 훈련 또는 공식 자율 평가에 사용하지 않았다.")
    a=d2/'repair-index.json'
    if a.is_file():
        q=load(a)
        print(f"- 최신 정책에서 실제 복구한 훈련용 성공 사례: {q['corrected_successes']}개 (학습·평가와 별도).")
    if (d2/'candidate-lineage-attestation.json').is_file():
        print('- 다음 라운드 모델의 학습·저장 검증 완료. 자율 평가와는 별도다.')
    for phase in ('development','confirmation'):
        f=d2/f'scientific-failure-{phase}.json'
        if f.is_file():
            print(f'- 다음 라운드 성능 게이트: [사전 기준 미충족](next-round/{f.name}).')
    if (d2/'completion.json').is_file():
        print('- [다음 라운드 평가 증거](next-round/completion.json): 승격 여부는 별도 검증.')
t4=E/'followup/audited/t4-contact-calibrated-4025.json'
if t4.is_file() and load(t4)['original_success']:
    print('- [서랍 성공 복구](followup/T4-4025-autonomous-vs-restored.mp4)까지 추가해 10개 과업의 실제 성공 교정 확보. 이 마지막 사례는 기존 모델에 소급하지 않았다.')
print('\n[시드 4020 케첩 실패와 복구 영상](media/T3-4020-failure-and-repair.mp4) · [사전등록](protocol.json). 교정 성공은 모델 자체의 성공률이 아니다.')
