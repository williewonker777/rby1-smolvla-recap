"""Select one predeclared full-training critic; refuse restarts that change data or outputs."""
import argparse
from pathlib import Path
from round2_repair import N, COHORT, load, need, save_new, sha

PR=N/'value-method-registration.json'
PRIMARY=N/'value'
OTHER=N/'value-ensemble'
SEL=N/'value-selection.json'
CORPUS=N/'corpus.json'
REPAIRS=N/'repair-index.json'
CHECKS={'full_cohort','common_macro_mae','common_failure_tail_mae','common_failure_tail_bias',
        't1_support','task_classes','legal_support','failed_terminal','oof_constant_gate'}


def preferred():
    spec=load(PR)
    need(spec['kind']=='round2-fixed-train-only-value-method-order-v1'
         and spec['order']==['primary','fixed_equal_prior_and_latest_ensemble']
         and spec['fallback_weights']==[.5,.5]
         and spec['do_not_use_policy_evaluation_outcomes_for_selection'] is True,
         'unregistered value selection')
    a=load(CORPUS)
    need(a['production_complete'] and not a['diagnostic_only'] and
         a['cohort_sha256']==sha(COHORT) and a['children_sha256']==sha(REPAIRS), 'full audited latest value input missing')
    f=PRIMARY/'fit-receipt.json'
    fit=load(f); checks=fit['checks']
    need(fit['manifest_sha256']==sha(CORPUS) and checks['full_cohort'] is True and
         fit['diagnostic_partial'] is False and CHECKS<=set(checks) and
         type(fit['passed']) is bool and all(type(checks[k]) is bool for k in CHECKS) and
         fit['passed']==all(checks.values()),'incomplete/nonclassifiable primary fit; fallback not authorized')
    files=[PRIMARY/'raw'/k for k in ('value-fold-0.pt','value-fold-1.pt','raw-diagnostics.npz','raw-report.json')]
    need(all(p.is_file() and p.stat().st_size>0 for p in files),'missing primary OOF model/predictions')
    return ('primary',PRIMARY) if fit['passed'] else ('fixed_equal_prior_and_latest_ensemble',OTHER)


def decision():
    name, root=preferred()
    paths={k:root/v for k,v in [('report','value-report.json'),('labels','value-labels.npz'),
                              ('verification','verification.json'),('fit_receipt','fit-receipt.json')]}
    v=load(paths['report']); proof=load(paths['verification']); fit=load(paths['fit_receipt'])
    need(fit['passed'] and fit['checks']['full_cohort']
         and v['viable'] and v['production_scope'] and v['eligible_for_round2_training'] is True and
         v['selection_eligible'] is False and v['manifest_sha256']==sha(CORPUS) and
         proof['exact_projected_predictions'] and proof['exact_reconstructed_labels'] and
         proof['value_report_sha256']==sha(paths['report']) and
         v['labels_sha256']==proof['labels_sha256']==sha(paths['labels']), 'requested critic did not pass independent production gates')
    return dict(kind='round2-verified-train-value-choice-v1',method=name,output_dir=str(root),
                method_registration_sha256=sha(PR),primary_fit_sha256=sha(PRIMARY/'fit-receipt.json'),
                corpus_sha256=sha(CORPUS),source_registry_sha256=sha(N/'round2-source-seal.sha256'),
                selected_files={k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()},
                no_policy_screen_used=True)


def selected_value_dir():
    d=decision()
    need(load(SEL)==d,'selected critic changed after immutable selection')
    return Path(d['output_dir'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('preferred','select','read'))
    a=p.parse_args()
    if a.command=='preferred': print(preferred()[0])
    elif a.command=='read': print(selected_value_dir())
    else:
        doc=decision()
        if SEL.is_file(): need(load(SEL)==doc,'value selection drift')
        else: save_new(SEL,doc)
        print(doc['output_dir'])
