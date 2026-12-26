**English** · [简体中文](KNOWN_ISSUES_zh.md)

# Known limits of the archived code

1. AirVLN declares `reset_discard_frames: 60`, but the historical adapter does not pass the value through the reset image path. Warmup is zero. Do not assume the first 60 frames were discarded.
2. One inspected HRIS checkpoint has γ near −0.00318 and nearly uniform selection weights. This observation alone does not establish the cause of poor unseen performance.
3. Local instruction keys come from word embeddings. Pooling is insensitive to word order at that step. Later language layers can still encode order.
4. The training configurations use `val_manifest: null`. There was no held-out validation during training.
5. `scripts/eval_airvln_verified.py` verifies adapter effects, safe LoRA merging, output agreement within tolerance and token shapes for the recorded E3/E4 steps only.
6. OpenFly checks dataset counts, parent checkpoint, Stage 1 selection and cache provenance. Keep these checks enabled. The frozen AirVLN core and OpenFly scripts have not been jointly retested on GPU.
7. Supply the matching custom Prism/Qwen2.5-0.5B model, processor and reviewed remote code. Upstream models with similar names may differ.

The snapshot preserves historical behavior. CPU checks do not establish accuracy on unseen routes.
