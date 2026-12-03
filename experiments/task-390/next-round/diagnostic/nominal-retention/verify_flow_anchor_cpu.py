"""Actual CPU compatibility on fixed successful TRAIN inputs, no optimizer."""
import numpy as np
import torch

import flow_anchor as a
from probe import H, REG, SPLITS, MODELS, source, c


def main():
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    current = c.load(REG)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
    models, pre = {}, {}
    for arm in ("B0","R4"):
        path, tag = MODELS[arm]
        model = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
        model.requires_grad_(False)
        models[arm] = model
        pre[arm] = make_pre_post_processors(model.config, pretrained_path=str(path),
                                       preprocessor_overrides={"device_processor":{"device":"cpu"}})[0]
    selected = [next(f for f in current["cases"] if f["task"]=="T3" and f["split"]==SPLITS[0]),
                next(f for f in current["cases"] if f["task"]=="T9" and f["split"]==SPLITS[1])]
    out=[]
    noise=torch.randn((1,a.CHUNK,a.FLOW),generator=torch.Generator().manual_seed(911))
    time=torch.tensor([.375])
    for f in selected:
        t, obs, target, text = source(f,True)[0]
        batches={}
        normalized_caches={}
        envelope={}
        for arm in models:
            raw = {k:v[None].clone() for k,v in obs.items()}
            raw.update(action=torch.from_numpy(target[None].copy()), task=[text])
            raw["action_is_pad"]=torch.zeros((1,a.CHUNK),dtype=torch.bool)
            b = pre[arm](raw)
            b["actions_id_pad"]=torch.zeros((1,a.CHUNK),dtype=torch.bool)
            name = tok.decode(b["observation.language.tokens"][0],skip_special_tokens=True).strip()
            a.need(name == (text if arm=="B0" else text+"\nAdvantage: positive"),"incorrect bound nominal prompt")
            # The flow calls read only the model inputs; drop all descriptive metadata.
            b={k:v for k,v in b.items() if isinstance(v,torch.Tensor)}
            batches[arm]=b
            with torch.no_grad():
                vel,_,res=a.field(models[arm],b,noise,time)
                actual=models[arm].prepare_action(b)
                rebuilt=(noise-actual-vel).square()
                error=float((rebuilt-res["losses_after_forward"]).abs().max())
                a.need(error <= 1e-6,"observed projection did not reconstruct stock flow loss")
                normalized_caches[arm]=actual
                envelope[arm]=dict(conditioning=name,stock_loss_reconstruction_max_error=error,velocity_is_gradless=not vel.requires_grad)
        a.need(torch.equal(normalized_caches["R4"],normalized_caches["B0"]),"physical normalization differs")
        with torch.no_grad():
            d=a.retention_term(models["R4"],models["B0"],batches["R4"],batches["B0"],noise,time,torch.tensor([True]))
        out.append(dict(task=f["task"],seed=f["seed"],stock_confirmed_frame=t,input_role=f["split"],
                        nominal_velocity_discrepancy_unitless=float(d),fields=envelope))
    c.save_once(H/"flow-anchor-cpu-proof.json",dict(kind="not-a-training-run-actual-flow-compatibility-v1",
          registration_sha256=c.sha(REG), primitive_sha256=c.sha(H/"flow_anchor.py"),
          matches_stock_smvl_loss=True, policy_weights_changed=False, optimizer_updates=0, actual_cpu_cases=out,
          caution="Verifies tensor interface and masks only. The discrepancy is not a selected weight or policy-performance evidence."))
    print("ACTUAL_B0_AND_R4_FLOW_INTERFACE_VERIFIED")


if __name__=="__main__":
    main()
