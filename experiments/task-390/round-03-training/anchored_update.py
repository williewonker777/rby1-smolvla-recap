"""Attach a fixed nominal loss without changing the stock counted actor update."""

from contextlib import contextmanager
import hashlib
import json

import torch


WEIGHT = 0.1
AUX_BATCH = 2


def require(ok, message):
    if not ok:
        raise ValueError(message)


class SequentialRetention:
    """Auxiliary graph first, then exactly one stock update/clip/step."""

    def __init__(self, stock_update, provider, term, updates):
        require(type(updates) is int and 0 < updates <= 1500, "invalid update budget")
        self.stock_update, self.provider, self.term = stock_update, provider, term
        self.updates, self.completed = updates, []
        self.failed = False

    def _backward_auxiliary(self, policy, accelerator, index):
        batch, fields, provenance = self.provider(index, accelerator.device)
        require(
            provenance["update"] == index
            and provenance["entries"] == list(range(AUX_BATCH * index, AUX_BATCH * (index + 1)))
            and len(provenance["arrays_sha256"]) == 64 and len(provenance["metadata_sha256"]) == 64,
            "incorrect auxiliary schedule/update binding",
        )
        policy.train()
        # Forward and backwards share Accelerate's stock scaler, but the
        # batch-two graph is freed on return before the batch-16 graph exists.
        with accelerator.autocast():
            unit = self.term(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), batch, fields)
            require(unit.ndim == 0 and unit.requires_grad and bool(torch.isfinite(unit)),
                    "invalid masked frozen-reference loss")
        accelerator.backward(WEIGHT * unit)
        return dict(provenance, loss_unweighted=float(unit.detach()))

    def __call__(self, train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                 lr_scheduler=None, lock=None, rabc_weights_provider=None):
        index = len(self.completed)
        require(
            not self.failed and index < self.updates and accelerator.num_processes == 1
            and accelerator.gradient_accumulation_steps == 1 and accelerator.sync_gradients
            and rabc_weights_provider is None,
            "retention requires the frozen single-step/single-process stock configuration",
        )
        require(all(p.grad is None for p in policy.parameters()), "unexpected preexisting optimizer gradients")
        try:
            observed = self._backward_auxiliary(policy, accelerator, index)
            result = self.stock_update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                                       lr_scheduler=lr_scheduler, lock=lock, rabc_weights_provider=rabc_weights_provider)
            require(not accelerator.optimizer_step_was_skipped
                    and all(p.grad is None for p in policy.parameters()),
                    "stock optimizer did not complete and clear the gradients")
        except BaseException:
            # Fail closed rather than silently counting or retrying a partial
            # forward/backward/optimizer transaction.
            self.failed = True
            raise
        self.completed.append(observed)
        return result

    def receipt(self):
        require(not self.failed and len(self.completed) == self.updates, "unsettled auxiliary update ledger")
        schedule = [
            (r["update"], r["entries"], r["arrays_sha256"], r["metadata_sha256"]) for r in self.completed
        ]
        sha = hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()
        return {
            "actor_completed_updates": self.updates, "auxiliary_draws": self.updates * AUX_BATCH,
            "coefficient": WEIGHT, "auxiliary_batch": AUX_BATCH,
            "aux_consumed_schedule_sha256": sha, "actual_aux_update_records": self.completed,
            "not_included_in_main_batch_size": True,
        }


@contextmanager
def attach(specialist, trainer, wrap_draw_counter, provider, term, updates):
    """Use only runtime hooks; sealed trainer, processor and sampler stay unchanged."""
    stock_count, stock_update = specialist.episode_draw_counts, trainer.update_policy
    wrapped = SequentialRetention(stock_update, provider, term, updates)
    specialist.episode_draw_counts = wrap_draw_counter(stock_count)
    trainer.update_policy = wrapped
    try:
        yield wrapped
    finally:
        specialist.episode_draw_counts = stock_count
        trainer.update_policy = stock_update
