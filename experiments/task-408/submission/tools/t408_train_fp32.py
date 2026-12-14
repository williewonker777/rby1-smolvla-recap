#!/usr/bin/env python3
"""TASK-408 (Claude 지시): course trainer with FP32 trainable parameters.

Usage: t408_train_fp32.py --max-vram-gb X -- <lerobot-train arguments>
The regular GPU invocation uses the course cap and PEAK report. Explicit CPU
runs skip CUDA accounting.
"""
import argparse
import atexit
from collections import Counter
from functools import wraps
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-vram-gb", type=float, default=7.5)
    args, rest = parser.parse_known_args()
    rest = rest[1:] if rest and rest[0] == "--" else rest

    # Inspect, but don't consume, LeRobot's device argument.
    device_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    device_parser.add_argument("--policy.device", dest="device")
    policy_args, _ = device_parser.parse_known_args(rest)
    cpu_only = policy_args.device == "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    if cpu_only:
        print("VRAM cap: not applicable (CPU)", flush=True)
    else:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.max_vram_gb * 1024**3 / total)
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        print(f"VRAM cap: {args.max_vram_gb} GB of {total / 1024**3:.1f} GB (fraction {fraction:.3f})", flush=True)

    @atexit.register
    def report_peak():
        reserved = 0.0 if cpu_only else torch.cuda.max_memory_reserved() / 1024**3
        allocated = 0.0 if cpu_only else torch.cuda.max_memory_allocated() / 1024**3
        print(f"PEAK torch reserved {reserved:.2f} GB, allocated {allocated:.2f} GB", flush=True)

    from lerobot.scripts import lerobot_train

    make_policy = lerobot_train.make_policy

    @wraps(make_policy)
    def make_policy_fp32(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        converted = elements = 0
        tensors_by_dtype = Counter()
        elements_by_dtype = Counter()
        for param in policy.parameters():
            if not param.requires_grad:
                continue
            if param.dtype != torch.float32:
                param.data = param.data.float()
                converted += 1
                elements += param.numel()
            dtype = str(param.dtype)
            tensors_by_dtype[dtype] += 1
            elements_by_dtype[dtype] += param.numel()
        print("FP32 trainable: " + json.dumps({
            "converted_tensors": converted,
            "converted_elements": elements,
            "trainable_tensor_dtypes": dict(tensors_by_dtype),
            "trainable_element_dtypes": dict(elements_by_dtype),
        }, sort_keys=True), flush=True)
        return policy

    old_argv = sys.argv
    lerobot_train.make_policy = make_policy_fp32
    sys.argv = ["lerobot-train", *rest]
    try:
        lerobot_train.main()
    finally:
        lerobot_train.make_policy = make_policy
        sys.argv = old_argv


if __name__ == "__main__":
    main()
