"""Optional next-run provenance only; do not attach to the sealed Round02 trainer.

Use the existing learner's post-update accounting; this observer only appends
keys validated from its physical frame metadata, not action values or labels.
"""
from collections import Counter
from functools import wraps

CHUNK = 50
EARLY = 10
KEY_PREFIX = "clock_frame_v1:"
SOURCES = ("oracle", "autonomous", "scripted_recovery")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def as_list(v):
    return v.tolist() if hasattr(v, "tolist") else list(v)


def check_row(e, t):
    need(type(t) is int and e["actor_start"] <= t < e["preterminal_actions"],
         "frame is outside the learner's eligible interval")
    if e["source"] == "scripted_recovery":
        need(e.get("correction_verified") is True and e["success"] is True,
             "failed teacher cannot reach the policy optimizer")
    else:
        need(e["source"] in SOURCES, "unknown physical source")


def role(e, t):
    check_row(e, t)
    if e["source"] != "scripted_recovery":
        return "ordinary"
    if t == e["actor_start"]:
        return "teacher_entry_on_clock" if t % CHUNK == 0 else "teacher_entry_off_clock"
    return "teacher_continuation_on_clock" if t % CHUNK == 0 else "teacher_continuation_off_clock"


def classify_batch(batch, episodes_by_id):
    """Return pending keys only; leave the processor's batch unmodified."""
    counts = Counter()
    fields = ("iter_global_episode", "iter_source", "iter_task", "iter_family", "iter_verified",
              "episode_index", "frame_index", "action_is_pad")
    for i, source, task, family, verified, physical, t, pad in zip(
            *(as_list(batch[k]) for k in fields), strict=True):
        need(type(i) is int and i in episodes_by_id, "unknown global training episode")
        e = episodes_by_id[i]
        need((source, task, family, physical) ==
             (e["source"], e["task"], e["family"], e["physical_episode_index"]),
             "frame provenance disagrees with sealed corpus")
        check_row(e, t)
        need(type(verified) in (int, bool) and verified == int(source == "scripted_recovery"),
             "frame provenance disagrees with verified correction")
        need(len(pad) == CHUNK and all(type(x) is bool for x in pad)
             and pad == [t+k >= e["preterminal_actions"] for k in range(CHUNK)],
             "frame and real action padding disagree")
        counts[f"{KEY_PREFIX}{i}:{t}"] += 1
    need(bool(counts), "empty provenance batch")
    return counts


def instrument_draw_counter(stock):
    """Wrap the existing private episode counter, not the learning function.

    The stock caller already transfers pending counts only after a successful
    update invocation. Nothing here launches a trainer or changes its sampler.
    """
    need(not getattr(stock, "clock_provenance_instrumented", False), "observer already attached")

    @wraps(stock)
    def history(batch, episodes_by_id):
        pending = classify_batch(batch, episodes_by_id)
        legacy = stock(batch, episodes_by_id)
        need(not any(k.startswith(KEY_PREFIX) for k in legacy), "counter namespace collision")
        need(sum(pending.values()) == sum(v for k, v in legacy.items() if k.startswith("episode:")),
             "clock count differs from stock episode count")
        return legacy + pending

    history.clock_provenance_instrumented = True
    return history


def audit_receipt(episodes_by_id, actor_run):
    """Require an exact reconciliation against a future counted update receipt."""
    counts = actor_run["optimizer_consumed_counts"]
    per_episode, per_source, per_family, roles, by_teacher_role = (
        Counter(), Counter(), Counter(), Counter(), Counter())
    first_ten = set()
    on_clock_entry = set()
    teacher_frames = 0
    for key, value in counts.items():
        if not key.startswith(KEY_PREFIX):
            continue
        _, ix, frame = key.split(":")
        i, t = int(ix), int(frame)
        need(f"{KEY_PREFIX}{i}:{t}" == key and type(value) is int and value > 0 and i in episodes_by_id,
             "malformed exact frame receipt")
        e = episodes_by_id[i]
        frame_role = role(e, t)
        roles[frame_role] += value
        per_episode[i] += value
        per_source[e["source"]] += value
        per_family[e["family"]] += value
        if e["source"] == "scripted_recovery":
            by_teacher_role[i, frame_role] += value
            teacher_frames += value
            if t-e["actor_start"] < EARLY:
                first_ten.add(i)
            if frame_role == "teacher_entry_on_clock":
                on_clock_entry.add(i)
    n = actor_run["steps"]*actor_run["batch_size"]
    need(counts["updates"] == actor_run["steps"] and sum(per_source.values()) == n and n > 0,
         "missing frame counts or mismatch to attempted and counted updates")
    need({f"episode:{k}": v for k, v in per_episode.items()} ==
         {k: v for k, v in counts.items() if k.startswith("episode:")}, "episode counts disagree")
    need({f"family:{k}": v for k, v in per_family.items()} ==
         {k: v for k, v in counts.items() if k.startswith("family:")}, "family counts disagree")
    need({f"verified_episode:{k}": v for k, v in per_episode.items() if
          episodes_by_id[k]["source"] == "scripted_recovery"} ==
         {k: v for k, v in counts.items() if k.startswith("verified_episode:")},
         "verified teacher draw counts disagree")
    need(all(counts.get(k, 0) == per_source[k] for k in SOURCES) and counts.get("verified_script", 0) == teacher_frames,
         "source counts disagree")
    return dict(draws=n, by_source=dict(per_source), by_decision_role=dict(roles),
                teacher_episodes_seen=len({i for i, _ in by_teacher_role}),
                first_ten_covered_teacher_episodes=sorted(first_ten),
                true_on_clock_entry_covered_teacher_episodes=sorted(on_clock_entry),
                note="A teacher-continuation row remains teacher-altered even when its clock is a multiple of fifty.")
