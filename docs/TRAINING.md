**English** · [简体中文](TRAINING_zh.md)

# Training and evaluation

Run these commands from the repository root with the package installed and the [external dependencies](THIRD_PARTY.md) available. Inspect generated configs before training. Verify the image paths in the manifests separately. Template rendering does not rewrite external datasets.

## AirVLN

```bash
python tools/materialize_configs.py --root /absolute/path/to/external/lightvln --output local_configs
python -m torch.distributed.run --standalone --nproc_per_node=2 -m aerial_openvla.training.train --config local_configs/airvln/base.yaml
python -m torch.distributed.run --standalone --nproc_per_node=2 -m aerial_openvla.training.train --config local_configs/airvln/stage1.yaml
python scripts/cache_native1t_postfusion.py --config local_configs/airvln/stage1.yaml --checkpoint /path/to/selected-stage1 --output /path/to/cache
python -m torch.distributed.run --standalone --nproc_per_node=2 -m aerial_openvla.training.train --config local_configs/airvln/stage2.yaml
```

Run each step after its predecessor completes. Stage 2 initializes from Base and loads the memory tokenizer from the selected Stage 1 checkpoint. Generate its cache with that same tokenizer. The historical selection was step 500. Preserve the original selection evidence.

Base and Stage 2 use 64 samples per GPU × 2 GPUs × 2 accumulation steps. Stage 1 uses 32 × 2 × 4. Both yield a batch of 256. Stage 1 freezes the policy and trains the Native1T tokenizer, projector and MEM_BOS. Stage 2 freezes the tokenizer and trains LoRA, pooling and HRIS, projection and the action head.

## OpenFly

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_openfly_minivla_observed8.py --config local_configs/openfly/base.yaml
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_openfly_instruction_pooler32_native1t_stage1_tfds.py --config local_configs/openfly/stage1.yaml --openfly-tfds-dir /path/to/tfds
python scripts/cache_openfly_pooler32_native1t_tfds_parallel.py --config local_configs/openfly/stage1.yaml --checkpoint /path/to/selected-stage1 --parent-checkpoint /path/to/base-epoch3 --tfds-dir /path/to/tfds --output /path/to/cache
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_openfly_instruction_pooler32_native1t_stage2_tfds.py --config local_configs/openfly/stage2.yaml --openfly-tfds-dir /path/to/tfds
```

The scripts check 1,608,400 frames and 100,221 episodes. Stage 1 selection records, the parent checkpoint and cache metadata must match the run. The cluster workflow that generated those records is external. Map the eight compact actions back to official IDs `(0, 1, 2, 3, 4, 5, 8, 9)` before scoring.

## AirVLN evaluation

```bash
AIRVLN_AUDIT_DIR=/path/to/eval-audit AIRVLN_WORKER_ID=0 python scripts/eval_airvln_verified.py --config local_configs/airvln/eval_unseen.yaml
```

Check simulator access, checkpoints and the AirVLN and OpenVLA paths. This single-worker unseen config uses LoRA checks for steps 13563 and 18084. For OpenFly, integrate `aerial_openvla.openfly.policy_adapter` with the external official platform.
