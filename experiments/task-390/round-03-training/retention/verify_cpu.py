"""Two real CPU cache witnesses; no GPU, optimizer, rollout, or production cache."""
import json
from pathlib import Path
import tempfile

import torch
import nominal_cache as m


def main():
    from lerobot.policies.factory import make_pre_post_processors
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    schedule=m.make_schedule(m.eligible_cases(),m.teacher_binding(),m.sha(m.CORPUS))
    m.verify_schedule(schedule)
    teacher=m.FrozenTeacher(schedule,'cpu')
    entries=schedule['entries'][:2]
    before=torch.random.get_rng_state().clone()
    b,noise,time,velocity,error=teacher.evaluate(entries)
    need_rng=torch.equal(before,torch.random.get_rng_state())
    m.need(need_rng,'teacher inference altered global RNG')
    # Only the positive preprocessor is loaded; there is no student model/update.
    pre=make_pre_post_processors(teacher.policy.config,
        pretrained_path=str(m.N/'specialist-ready/deploy/pretrained_model'),
        preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
    student=m.model_batch(pre,m.raw_batch(schedule,entries))
    with tempfile.TemporaryDirectory(dir=m.HERE) as tmp:
        p=Path(tmp)/'witness.npz'
        receipt=m.cache_write(p,schedule,entries,b,noise,time,velocity)
        loaded=m.cache_load(p,receipt,schedule,entries,student)
        with torch.no_grad():
            fresh,_,_=m.field(teacher.policy,b,loaded['noise'],loaded['time'])
        max_error=float((loaded['velocity']-fresh.float()).abs().max())
        m.need(max_error==0,'fresh/cached B0 fields differ')
        m.need(torch.equal(loaded['noise'],noise)and torch.equal(loaded['time'],time),'noise/time changed in storage')
        # Real negative test: conditioning and physical inputs must both be correct.
        try:m.cache_load(p,receipt,schedule,entries,b)
        except ValueError as err:m.need('conditioning' in str(err),'wrong rejection')
        else:raise ValueError('original student prompt incorrectly accepted')
    out=dict(kind='prospective-nominal-cache-actual-cpu-witness-v1',optimizer_updates=0,
             production_cache_created=False,physical_entries=entries,
             schedule_sha256=m.digest(schedule),teacher_binding=schedule['teacher'],
             positive_processor_path=str(m.N/'specialist-ready/deploy/pretrained_model'),
             stored_velocity_dtype='float32',original_velocity_dtype=str(velocity.dtype),
             stock_loss_reconstruction_max_error=error,cached_vs_fresh_max_error=max_error,
             matching_normalized_physical_inputs=True,teacher_frozen=True,
             original_teacher_positive_student_roles_verified=True,
             global_rng_unchanged=need_rng,noise_distinct=not torch.equal(noise[0],noise[1]),
             native_beta_sampled_times=time.tolist(),
             auxiliary_rows=3000,task_counts={t:sum(e['task']==t for e in schedule['entries'])for t in m.TASKS})
    with (m.HERE/'cpu-witness.json').open('x')as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
    print('REAL_CPU_CACHE_PROOF: 2 nominal views; stock loss error',error,'fresh velocity error',max_error)


if __name__=='__main__':main()
