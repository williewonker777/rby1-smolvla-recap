"""Use synthetic data only in tmp to exercise ordering; real partial pilot cannot authorize."""
import pytest
import select_round2_value as s


def state(tmp_path, mon):
    for key,p in [('N',tmp_path),('PR',tmp_path/'spec.json'),('PRIMARY',tmp_path/'value'),
                  ('OTHER',tmp_path/'value-ensemble'),('SEL',tmp_path/'choice.json'),
                  ('CORPUS',tmp_path/'corpus.json'),('REPAIRS',tmp_path/'repairs.json'),
                  ('COHORT',tmp_path/'cohort.json')]:
        mon.setattr(s,key,p)
    s.save_new(s.PR,dict(kind='round2-fixed-train-only-value-method-order-v1',
        order=['primary','fixed_equal_prior_and_latest_ensemble'],fallback_weights=[.5,.5],
        do_not_use_policy_evaluation_outcomes_for_selection=True))
    s.save_new(s.REPAIRS,{})
    s.save_new(s.COHORT,{})
    s.save_new(s.CORPUS,dict(production_complete=True,diagnostic_only=False,
                             cohort_sha256=s.sha(s.COHORT),children_sha256=s.sha(s.REPAIRS)))


def primary_fit(pass_gate):
    checks={k:True for k in s.CHECKS}
    checks['common_macro_mae']=pass_gate
    s.save_new(s.PRIMARY/'fit-receipt.json',dict(manifest_sha256=s.sha(s.CORPUS),checks=checks,
                                               diagnostic_partial=False,passed=pass_gate))
    raw=s.PRIMARY/'raw'
    raw.mkdir()
    for leaf in ('value-fold-0.pt','value-fold-1.pt','raw-diagnostics.npz','raw-report.json'):
        (raw/leaf).write_bytes(b'test only')


def test_primary_first_even_if_fallback_exists(tmp_path,monkeypatch):
    state(tmp_path,monkeypatch)
    primary_fit(True)
    s.OTHER.mkdir()
    assert s.preferred()==('primary',s.PRIMARY)


def test_only_complete_numeric_scientific_failure_releases_fallback(tmp_path,monkeypatch):
    state(tmp_path,monkeypatch)
    primary_fit(False)
    assert s.preferred()==('fixed_equal_prior_and_latest_ensemble',s.OTHER)
    (s.PRIMARY/'raw/value-fold-1.pt').unlink()
    with pytest.raises(ValueError,match='missing primary OOF'):
        s.preferred()


def test_real_pilot_is_not_complete_value_input(tmp_path,monkeypatch):
    d=s.N/'diagnostic/pilots-with-t4'
    state(tmp_path,monkeypatch)
    monkeypatch.setattr(s,'CORPUS',d/'corpus.json')
    monkeypatch.setattr(s,'PRIMARY',d/'value')
    with pytest.raises(ValueError,match='full audited latest value input'):
        s.preferred()
    assert not (d/'value/value-labels.npz').exists()
