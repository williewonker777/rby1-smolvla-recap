"""Prospective flow-field retention primitive; not attached to a current trainer."""
import torch

CHUNK = 50
ACT = 16
FLOW = 32
CONDITION_FIELDS = {"task", "observation.language.tokens", "observation.language.attention_mask"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def field(policy, batch, noise, time):
    """Use the actual stock training forward and capture its one velocity head."""
    need(policy.config.chunk_size == CHUNK and policy.config.max_action_dim == FLOW
         and policy.config.action_feature.shape[0] == ACT and not policy.config.adapt_to_pi_aloha,
         "unregistered SmolVLA flow shape or action adaptation")
    action = batch["action"]
    need(action.ndim == 3 and action.shape[1:] == (CHUNK, ACT)
         and noise.shape == (len(action),CHUNK,FLOW)
         and time.shape == (len(action),) and action.device == noise.device == time.device
         and torch.isfinite(action).all() and torch.isfinite(noise).all()
         and torch.isfinite(time).all() and (time >= 0).all() and (time <= 1).all(),
         "wrong shared flow observation, action, noise, or time")
    captured = []
    hook = policy.model.action_out_proj.register_forward_hook(lambda _m,_a,y: captured.append(y))
    try:
        regular, diagnostics = policy.forward(dict(batch), noise=noise, time=time)
    finally:
        hook.remove()
    need(len(captured) == 1 and captured[0].shape == noise.shape and torch.isfinite(captured[0]).all(),
         "stock model does not expose exactly one finite velocity field")
    return captured[0], regular, diagnostics


def validate_views(new, baseline):
    """Require same normalized physical observations/actions; only prompts may differ."""
    need(set(new) == set(baseline),"student and reference preprocessing keys differ")
    for key in set(new)-CONDITION_FIELDS:
        a,b = new[key],baseline[key]
        need(isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor)
             and a.dtype==b.dtype and a.device==b.device and torch.equal(a,b),
             "non-language input differs: "+key)


def masked_distance(new, baseline, is_pad, is_nominal):
    """Teacher gradients are always stopped; exclude nominal-invalid and padded tokens."""
    need(new.ndim==3 and new.shape==baseline.shape and new.shape[1:]==(CHUNK,FLOW)
         and new.device==baseline.device==is_pad.device==is_nominal.device
         and is_pad.shape==new.shape[:2] and is_nominal.shape==(len(new),)
         and is_pad.dtype==is_nominal.dtype==torch.bool
         and torch.isfinite(new).all() and torch.isfinite(baseline).all(), "invalid retention masks or flow")
    valid = (~is_pad) & is_nominal[:,None]
    if not valid.any():
        return new[:,:,:ACT].sum()*0.0
    residual = (new[:,:,:ACT].float()-baseline[:,:,:ACT].detach().float())[valid]
    return residual.square().mean()


def retention_term(new_policy, teacher_policy, new_batch, teacher_batch, noise, time, is_nominal):
    """Alternate positive prompt view only; caller decides weighting in a future registration.

    The stock RECAP gradients/labels should be calculated in their original
    main pass, with this function receiving a separately tokenized nominal
    view. This module does not implement or launch any optimizer.
    """
    need(teacher_policy is not new_policy and not teacher_policy.training and
         all(not p.requires_grad for p in teacher_policy.parameters()), "teacher must be distinct and frozen in eval mode")
    validate_views(new_batch, teacher_batch)
    with torch.no_grad():
        teacher, _, _ = field(teacher_policy, teacher_batch, noise, time)
    new, _, _ = field(new_policy, new_batch, noise, time)
    return masked_distance(new, teacher, new_batch["actions_id_pad"], is_nominal)
