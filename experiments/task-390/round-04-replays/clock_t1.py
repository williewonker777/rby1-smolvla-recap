"""An exclusive native query route, only for the genuine failed R5 TRAIN T1/4040.

Use only inside the full cohort + pre-intent + live meter/lock protected replay.
Original plant, grasp plan and success latch stay exactly the same.
"""

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np


HERE=Path(__file__).resolve().parent
E=HERE.parent
SOURCE=E/"code/repair_round01_grasp.py"
SOURCE_SHA="63c5015355fb0f0d1ce0e8ceabadc593e01655c8172023f9aef24b0d3826530a"
ANALYSIS=E/"round-04-analysis"
DIAG=ANALYSIS/"t1-native-empty-grasp"
LEAF=DIAG/"route-preflight/leaf.py"
LEAF_SHA="150e5717dcd5085fd2c5a89e8fefd2de6c55037a9a2dc27ef85fed9ce8440260"
LEDGER=ANALYSIS/"native-grid-t4-ledger-preflight/action_ledger.py"
KEY=("T1",4040)
CUT=100
ROUTE="T1-R5-native-100-exact-original-stock-guard-v1"
FALLBACK_REASON="live original object-height/distance/closed-retreat rule absent"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def leaf():
    check(sha(LEAF)==LEAF_SHA,"clock leaf changed")
    spec=importlib.util.spec_from_file_location("locked_t1_native_leaf",LEAF)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def transform():
    """Reject source drift and install only fixed, reviewable collector seams."""
    check(sha(SOURCE)==SOURCE_SHA,"original factory grasp source changed")
    text=SOURCE.read_text()

    def once(old,new):
        nonlocal text
        check(text.count(old)==1,"ambiguous stock grasp clock seam")
        text=text.replace(old,new,1)

    once("                if failure_evidence(history) is not None:\n",
         "                clock_proof = _native_clock.before(t,state,ts,history[-1])\n"
         "                if clock_proof is not None:\n")
    once("                    proof = failure_evidence(history)\n","                    proof = clock_proof\n")
    once('            ds.add_frame({"task": m["instruction"], "observation.state": state, "action": action,\n',
         '            clock_flags = (env.grip_open["right"], env.grip_open["left"])\n'
         '            if t < _native_clock.cut:\n'
         '                _native_clock.entry.selected(t,action,target,clock_flags)\n'
         '            ds.add_frame({"task": m["instruction"], "observation.state": state, "action": action,\n')
    once("            env.apply(target)\n",
         "            if t < _native_clock.cut:\n"
         "                _native_clock.entry.apply(t,target,clock_flags,env.apply)\n"
         "            else:\n"
         "                env.apply(target)\n")
    once('        (pending / "manifest.json").write_text(json.dumps(out, indent=2))\n',
         '        out["clock_intervention"] = _native_clock.terminal_route(boundary)\n'
         '        (pending / "manifest.json").write_text(json.dumps(out, indent=2))\n')
    return text


def bindings():
    l=leaf()
    l.load_inputs()  # Checks the actual previously sealed TRAIN source and both real analyses.
    paths=(Path(__file__),SOURCE,LEAF,LEDGER,DIAG/"proof.json",DIAG/"tcp-clock-proof.json")
    return dict(method=ROUTE, task=KEY[0], seed=KEY[1], clock=50, takeover=CUT,
                source_sha256={str(p):sha(p) for p in paths},
                instrumented_stock_sha256=hashlib.sha256(transform().encode()).hexdigest(),
                no_other_trigger_or_teacher_fallback=True)


def checked_object_gate(fn):
    try:
        return fn()
    except ValueError as exc:
        # A healthy exact replay may simply lack the stock object proof.
        # Continue ONLY the original unmodified failure replay in that case.
        if str(exc)!=FALLBACK_REASON:
            raise
        return None


class Runtime:
    cut=CUT

    def __init__(self,module,expected_patch):
        self.entry=module.NativeLeaf()
        self.status=None
        self.expected_patch=expected_patch

    def before(self,t,state,times,row):
        if t>CUT:
            check(self.status=="stock_object_gate_absent_no_teacher","invalid late route")
            return None
        result=checked_object_gate(lambda:self.entry.observe(t,state,times,row))
        if t==CUT:
            self.status="native_takeover" if result is not None else "stock_object_gate_absent_no_teacher"
        return result

    def terminal_route(self,boundary):
        check((boundary==CUT and self.status=="native_takeover")
              or (boundary is None and self.status=="stock_object_gate_absent_no_teacher"),
              "physical branch never reached registered native query; neither teacher nor no-takeover certifiable")
        return dict(method=ROUTE,clock=CUT,status=self.status,instrumented_stock_sha256=self.expected_patch,
                    old_teacher_plan=True,no_shifted_labels=True)


def compose(parent, original, pinned):
    check(pinned==bindings() and Path(parent)==leaf().PARENT and (original["task"],original["seed"])==KEY
          and original["success_original"] is False,"native input or predeclared route changed")
    m=ModuleType("clock_t1_registered_collector")
    m.__file__=str(SOURCE)
    m._native_clock=Runtime(leaf(),pinned["instrumented_stock_sha256"])
    exec(compile(transform(),str(SOURCE)+"#clock100","exec"),m.__dict__)

    def validate(p):
        check(Path(p).resolve()==Path(parent),"wrong native parent")
        return dict(original)

    m.validate_parent=validate
    return m


def validate_outcome(prior,child,parent,pm,policy,pinned):
    """Same physical audits plus independent proof of the allowed exact t100 trigger."""
    check(pinned==bindings() and Path(parent)==leaf().PARENT,"unbound native audit")
    m=prior.load(child/"manifest.json")
    task,seed=KEY
    prior.baseline.check_outcome(m,task,seed,m["success_original"],policy)
    check(not (child/"error.json").exists() and not child.with_name(child.name+".pending").exists()
          and m["action_source"]=="scripted_recovery" and m["collector_sha256"]==SOURCE_SHA
          and Path(m["parent"])==parent and m["parent_manifest_sha256"]==sha(parent/"manifest.json")
          and m["parent_execution_sha256"]==sha(parent/"execution.npz")
          and m["no_reset_after_takeover"] is True, "unbound physical native child")
    for key in ("scene_sha256","sources_sha256","joint_names","action_names","instruction","camera_keys",
                "physics_dt","self_collision","fps","n_action_steps"):
        check(m[key]==pm[key],"native run changed original "+key)
    l=leaf()
    expected=l.load_inputs()
    def only_t100(a, t, limit):
        check(t==task and limit>CUT,"incomplete registered query")
        p=checked_object_gate(lambda:l.audit_prefix(expected,states=a["states"][:CUT+1],
                               camera_times=a["camera_times"][:CUT+1],actions=a["actions"][:CUT],
                               targets=a["simulator_targets"][:CUT],history=a["diagnostics"][:CUT+1]))
        return (CUT,p) if p is not None else (None,None)
    with np.load(child/"execution.npz",allow_pickle=False) as x, np.load(parent/"execution.npz",allow_pickle=False) as y:
        result=prior.verify_arrays(m,pm,x,y,only_t100)
        cut=result["cut"]
        check(result["error"]==0.,"not exact observed replay")
        if cut is None:
            check(all(np.array_equal(x[k],y[k]) for k in ("states","actions","simulator_targets","camera_times")),
                  "no-takeover must preserve complete original")
        expected_route=dict(method=ROUTE,clock=CUT,status="native_takeover" if cut is not None else
                            "stock_object_gate_absent_no_teacher",
                            instrumented_stock_sha256=pinned["instrumented_stock_sha256"],
                            old_teacher_plan=True,no_shifted_labels=True)
        check(m["clock_intervention"]==expected_route,"registered intervention custody mismatch")
        prior.validate_saved_dataset(child/"dataset",x["states"],x["actions"],prior.SHAPES)
    with np.load(child/"terminal_observation.npz",allow_pickle=False) as z:
        prior.validate_observation(z["state"],z,prior.SHAPES)
    d,=prior.read_dataset(child/"dataset")
    check(d["numeric_sha256"]==result["numeric_sha256"] and d["instruction"]==m["instruction"]
          and d["row_count"]==m["executed_actions"],"native physical data identity differs")
    win=m["success_original"]
    return dict(task=task,seed=seed,family=f"{task}:{seed}",child=str(child),parent=str(parent),
                original_success=win,actor_positive_eligible=bool(win and cut is not None),
                critic_eligible=cut is not None,disposition=prior.disposition(cut,win),
                source="scripted_recovery",verified_only_for_train=True,evaluation_use=False,
                scientific_scope="latest_policy_train_no_eval",native_clock_route=expected_route,
                files_sha256={str(f.relative_to(child)):sha(f) for f in sorted(child.rglob("*")) if f.is_file()},
                **result)
