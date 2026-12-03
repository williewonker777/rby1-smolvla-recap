import hashlib,json
from pathlib import Path
OUT=Path(__file__).resolve().parent;E=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=dict(experiment='one causal-history critic; train-only, ineligible for policy/finalist selection',
 corpus=str(E/'round-01/corpus.json'),features=str(E/'cache/features'),
 comparison='frozen finalized round-01 snapshot critic; no screen/confirm/public outcomes',
 change='Input [current592,current-minus-lag4,current-minus-lag12]; clamp past index to episode first observation; no future or episode crossings',
 fixed=dict(seed=1000,updates_per_fold=1600,folds=2,fold_group='task:seed',train_stride=8,batch_size=128,adamw_lr=.001,adamw_weight_decay=.01,n_step=50,bins=201,calibration='latest autonomous seeds4025..29,task60th percentile',true_outcomes=True,forced_positive='verified successful corrective suffix only'),
 capacity=dict(snapshot_parameters=213193,temporal_parameters=516297,hidden_widths=[256,128],caveat='larger first layer and altered RNG consumption; not capacity-matched causal attribution'),
 preregistered_success=dict(global_macro_mae='<=1.02 times frozen baseline',
 failed_autonomous_terminal50_macro_mae='<=0.98 times frozen baseline',
 failed_autonomous_terminal50_macro_absolute_episode_bias='<=0.98 times frozen baseline; absolute episode mean(pred-target), average episodes then tasks',
 t1_oracle_t47_58_support='>=60% positive and no more than10percentage points below frozen baseline',
 all_required=True,diagnostics_not_targets=['failed-tail label positivity','12 certified grasp failure windows']),
 stopping_rule='one full fit only; do not tune or retry hyperparameters from result',
 hashes={str(f):sha(f) for f in [E/'round-01/corpus.json',E/'round-01/value/value-labels.npz',E/'round-01/value/value-report.json',E/'code/train-lib/iter_recap_value.py',OUT/'temporal_fit.py',OUT/'causal_features.py',OUT/'test_causal_features.py']})
with (OUT/'preregistration.json').open('x') as f:json.dump(p,f,indent=2)
(OUT/'preregistration.sha256').write_text(sha(OUT/'preregistration.json')+'  preregistration.json\n')
print('PREREGISTERED',sha(OUT/'preregistration.json'))
