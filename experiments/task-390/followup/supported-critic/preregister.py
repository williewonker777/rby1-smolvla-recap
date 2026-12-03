import hashlib,json
from pathlib import Path
OUT=Path(__file__).resolve().parent;E=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=dict(experiment='one legal-support finite-horizon categorical critic; train-only, ineligible for policy/finalist selection',
 corpus=str(E/'round-01/corpus.json'),features=str(E/'cache/features'),
 comparison='frozen finalized round-01 snapshot critic; no screen/confirm/public outcomes',
 support='L=-1+t/(2H), u=(G-L)/(-L),201 bins on [0,1], decode L+(-L)*E[u]; eps=max(1e-7,task training percentile60); no label forcing to40%',change='Input current592 + t/fixed official task horizon H; H is benchmark constant, never true episode length; no future, padding, outcomes or controller input; actor remains clock-free',
 fixed=dict(seed=1000,updates_per_fold=1600,folds=2,fold_group='task:seed',train_stride=8,batch_size=128,adamw_lr=.001,adamw_weight_decay=.01,n_step=50,bins=201,calibration='latest autonomous seeds4025..29,task60th percentile',true_outcomes=True,forced_positive='verified successful corrective suffix only'),
 capacity=dict(snapshot_parameters=213193,horizon_parameters=213449,hidden_widths=[256,128],caveat='one extra scalar,256 additional parameters; initialization RNG consumption differs'),
 preregistered_success=dict(global_macro_mae='<=1.02 times frozen baseline',
 failed_autonomous_terminal50_macro_mae='<=0.98 times frozen baseline',
 failed_autonomous_terminal50_macro_absolute_episode_bias='<=0.98 times frozen baseline; absolute episode mean(pred-target), average episodes then tasks',
 t1_oracle_t47_58_support='>=60% positive and no more than10percentage points below frozen baseline',
 legal_support='all predictions within [L(t),0] tolerance1e-7',failed_full_horizon_autonomous_terminal50_positives='exactly zero by MC support bound, not outcome override',calibration='every task both classes and >=10% actual latest-autonomous positives',certified_empty_retreat_positive_share='report only; no gate or tuning',all_required=True),
 stopping_rule='one full fit only; do not tune or retry hyperparameters from result',
 hashes={str(f):sha(f) for f in [E/'round-01/corpus.json',E/'round-01/value/value-labels.npz',E/'round-01/value/value-report.json',E/'code/train-lib/iter_recap_value.py',OUT/'supported_fit.py',OUT/'horizon_features.py',OUT/'legal_support.py',OUT/'test_support.py',OUT/'prior-support-violations.json']})
with (OUT/'preregistration.json').open('x') as f:json.dump(p,f,indent=2)
(OUT/'preregistration.sha256').write_text(sha(OUT/'preregistration.json')+'  preregistration.json\n')
print('PREREGISTERED',sha(OUT/'preregistration.json'))
