"""CPU arithmetic, transaction and restoration tests; not a GPU memory claim."""

import contextlib
import unittest
from types import SimpleNamespace

import torch

from anchored_update import SequentialRetention, WEIGHT, attach


class Accelerator:
    device = torch.device("cpu")
    num_processes = gradient_accumulation_steps = 1
    sync_gradients = True
    optimizer_step_was_skipped = False

    def __init__(self):
        self.backwards = 0

    def autocast(self):
        return contextlib.nullcontext()

    def unwrap_model(self, model, keep_fp32_wrapper=True):
        return model

    def backward(self, term):
        self.backwards += 1
        term.backward()

    def clip_grad_norm_(self, parameters, norm):
        return torch.nn.utils.clip_grad_norm_(parameters, norm)


class CountingSGD(torch.optim.SGD):
    def __init__(self, params):
        super().__init__(params, lr=0.03)
        self.count = 0

    def step(self, *args, **kwargs):
        self.count += 1
        return super().step(*args, **kwargs)


def model():
    m = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        m.weight[:] = torch.tensor([[0.25, 0.6]], dtype=torch.float64)
    return m


X = torch.tensor([[1., 2.], [-3., -4.]], dtype=torch.float64)
Y = torch.tensor([[11.], [3.]], dtype=torch.float64)
MAIN = torch.tensor([[2., 4.], [-2., 3.]], dtype=torch.float64)


def term(policy, aux, fields):
    return (policy(aux) - fields).square().mean()


def provider(index, device):
    assert device == X.device
    return X, Y, dict(update=index, entries=[2 * index, 2 * index + 1],
                      arrays_sha256="a" * 64, metadata_sha256="b" * 64)


def original(metrics, policy, batch, optimizer, clip, accelerator, lr_scheduler=None,
             lock=None, rabc_weights_provider=None):
    accelerator.backward(policy(batch).square().mean())
    torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
    optimizer.step()
    optimizer.zero_grad()
    if lr_scheduler:
        lr_scheduler.step()
    return metrics, {"stock": True}


class HookTests(unittest.TestCase):
    def test_sequential_matches_summed_loss_one_step(self):
        a, b = model(), model()
        oa, ob = CountingSGD(a.parameters()), CountingSGD(b.parameters())
        sa, sb = (torch.optim.lr_scheduler.StepLR(o, 1, gamma=.95) for o in (oa, ob))
        accelerator = Accelerator()
        wrapped = SequentialRetention(original, provider, term, 2)
        for _ in range(2):
            self.assertEqual(wrapped(None, a, MAIN, oa, 0.7, accelerator, sa), (None, {"stock": True}))
            (b(MAIN).square().mean() + WEIGHT * term(b, X, Y)).backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(), .7)
            ob.step()
            ob.zero_grad()
            sb.step()
        torch.testing.assert_close(a.weight, b.weight, atol=1e-15, rtol=1e-15)
        self.assertEqual((oa.count, ob.count, sa.last_epoch, sb.last_epoch, accelerator.backwards), (2, 2, 2, 2, 4))
        r = wrapped.receipt()
        self.assertEqual((r["actor_completed_updates"], r["auxiliary_draws"], r["coefficient"]), (2, 4, .1))
        self.assertEqual([v["entries"] for v in r["actual_aux_update_records"]], [[0, 1], [2, 3]])

    def test_pinned_lerobot_update_composes_without_a_second_step(self):
        from lerobot.scripts.lerobot_train import update_policy

        class Policy(torch.nn.Linear):
            def forward(self, batch):
                return super().forward(batch).square().mean(), {}

        a = Policy(2, 1, bias=False, dtype=torch.float64)
        b = model()
        with torch.no_grad():
            a.weight.copy_(b.weight)
        oa, ob = CountingSGD(a.parameters()), CountingSGD(b.parameters())
        loss = lambda m, x, y: (torch.nn.functional.linear(x, m.weight) - y).square().mean()
        wrapped = SequentialRetention(update_policy, provider, loss, 1)
        metrics = SimpleNamespace()
        observed, _ = wrapped(metrics, a, MAIN, oa, .5, Accelerator())
        (b(MAIN).square().mean() + WEIGHT * term(b, X, Y)).backward()
        torch.nn.utils.clip_grad_norm_(b.parameters(), .5)
        ob.step()
        torch.testing.assert_close(a.weight, b.weight, atol=1e-15, rtol=1e-15)
        self.assertIs(observed, metrics)
        self.assertEqual(oa.count, 1)
        self.assertEqual(wrapped.receipt()["auxiliary_draws"], 2)

    def test_partial_in_transaction_never_counted(self):
        def raises_after_aux(*args, **kwargs):
            raise RuntimeError("stock failed")

        m = model()
        o = CountingSGD(m.parameters())
        wrapped = SequentialRetention(raises_after_aux, provider, term, 1)
        with self.assertRaisesRegex(RuntimeError, "stock failed"):
            wrapped(None, m, MAIN, o, 0.7, Accelerator())
        self.assertEqual(o.count, 0)
        self.assertEqual(wrapped.completed, [])
        with self.assertRaisesRegex(ValueError, "unsettled"):
            wrapped.receipt()
        with self.assertRaisesRegex(ValueError, "frozen single-step"):
            wrapped(None, m, MAIN, o, .7, Accelerator())

    def test_stale_provenance_cannot_reach_optimizer(self):
        m = model()
        o = CountingSGD(m.parameters())
        wrapped = SequentialRetention(original, lambda *_: provider(1, X.device), term, 1)
        with self.assertRaisesRegex(ValueError, "schedule/update"):
            wrapped(None, m, MAIN, o, .7, Accelerator())
        self.assertEqual(o.count, 0)

    def test_skipped_amp_is_not_a_completed_update(self):
        m = model()
        o = CountingSGD(m.parameters())
        wrapped = SequentialRetention(original, provider, term, 1)
        a = Accelerator()
        a.optimizer_step_was_skipped = True
        with self.assertRaisesRegex(ValueError, "did not complete"):
            wrapped(None, m, MAIN, o, .7, a)
        self.assertEqual(wrapped.completed, [])

    def test_stale_gradients_refused(self):
        m = model()
        o = CountingSGD(m.parameters())
        term(m, X, Y).backward()
        wrapped = SequentialRetention(original, provider, term, 1)
        with self.assertRaisesRegex(ValueError, "preexisting optimizer gradients"):
            wrapped(None, m, MAIN, o, .7, Accelerator())
        self.assertEqual(o.count, 0)

    def test_overlay_restores_original_functions_even_after_failure(self):
        old = object()
        specialist = SimpleNamespace(episode_draw_counts=old)
        trainer = SimpleNamespace(update_policy=original)
        sentinel = object()
        with self.assertRaisesRegex(RuntimeError, "force"):
            with attach(specialist, trainer, lambda _: sentinel, provider, term, 1) as wrapped:
                self.assertIs(trainer.update_policy, wrapped)
                self.assertIs(specialist.episode_draw_counts, sentinel)
                raise RuntimeError("force")
        self.assertIs(trainer.update_policy, original)
        self.assertIs(specialist.episode_draw_counts, old)


if __name__ == "__main__":
    unittest.main()
