# Reproduction and scope

Only this diagnostic directory is written. Models, original TRAIN trajectories, and archived predictions are read-only. No simulator, GPU, current official evaluation, remote, or optimizer is used.

```bash
source agent-workflow/local/workspaces/task-387-rby1-smolvla-recap/lab-env.bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$PWD/agent-workflow/local/evidence/task-390-recap-iterations/round-03-analysis/r5-nominal-retention
cd agent-workflow/local/workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer
export PYTHONPATH="$PWD/vla_lab/scripts"
# Run once only: immutable provenance and outputs use exclusive file creation.
nice -n 8 ./run_python.sh -B "$O/probe.py" bind
./run_python.sh -B "$O/test_probe.py"
nice -n 8 ./run_python.sh -B "$O/probe.py" sample
nice -n 8 ./run_python.sh -B "$O/probe.py" audit
```

Actual first sampling attempt omitted vla_lab/scripts from PYTHONPATH and failed during processor loading before any inference. See sampling.log. The successful retry uses the commands above; sampling-retry.log preserves its actual output. No weight, threshold, observation, noise seed, or recorded-command target was changed on retry.

The exact archived observations/protocol are imported from their SHA-bound producer. R4/R5 model.safetensors match supplied frozen producer identities. Their complete deployment file hashes and every original TRAIN input are recorded before new sampling in cases.json and reverified at sampling/audit. Archived predictions are independently recomputed against commands and original audit values before reuse.
