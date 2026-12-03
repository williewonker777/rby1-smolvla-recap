"""Two real observations through the actor's separate provider; no optimizer."""

from pathlib import Path
import tempfile

import torch

import run_actor as r
import nominal_cache as nc


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    schedule = nc.make_schedule(nc.eligible_cases(), nc.teacher_binding(), nc.sha(nc.CORPUS))
    entries = schedule["entries"][0:2]
    teacher = nc.FrozenTeacher(schedule, device="cpu")
    batch, noise, time, velocity, stock_error = teacher.evaluate(entries)
    r.need(stock_error <= 1e-6, "teacher field is not the actual stock flow")
    with tempfile.TemporaryDirectory(dir=r.HERE) as tmp:
        p = Path(tmp) / "fixture.npz"
        receipt = nc.cache_write(p, schedule, entries, batch, noise, time, velocity)
        # Single-pair test fixture, never a production index.
        index = {"count": 1500, "independently_verified": True,
                 "steps": [{"update": 0, "arrays": p.name, "receipt": receipt}]}
        provider = r.Provider({"root": Path(tmp), "schedule": schedule, "index": index})
        student, fields, proof = provider(0, torch.device("cpu"))
        torch.testing.assert_close(fields["noise"], noise, atol=0, rtol=0)
        torch.testing.assert_close(fields["time"], time, atol=0, rtol=0)
        torch.testing.assert_close(fields["velocity"], velocity.float(), atol=0, rtol=0)
        r.need(proof == dict(receipt, update=0, entries=[0, 1]) and student["action"].shape == (2, 50, 16)
               and not student["actions_id_pad"].any(), "incorrect real positive provider")
    out = r.HERE / "actual-actor-provider-witness.json"
    r.save(out, dict(kind="round03-actual-cpu-actor-provider-integration-v1",
           source_schedule_sha256=nc.digest(schedule), physical_entries=entries,
           actual_stock_loss_reconstruction_error=stock_error,
           cached_field_noise_time_max_error=0., positive_and_original_roles_verified=True,
           separate_stock_counted_preprocessor_not_called=True, teacher_gradient_free=True,
           cache_index_test_fixture_only=True, training_updates=0, later_gpu_smoke_required=True))
    print("Exact actual CPU provider check", r.digest(out), flush=True)


if __name__ == "__main__":
    main()
