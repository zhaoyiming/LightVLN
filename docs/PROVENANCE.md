**English** · [简体中文](PROVENANCE_zh.md)

# Snapshot provenance

The snapshot was assembled on 2 October 2026 from files saved on 9–12 September. The core in `src/aerial_openvla` comes from the frozen AirVLN evaluation for run 611352. Cache generation comes from the associated training sources. OpenFly support scripts come from the 9 September training snapshot. The [manifest](source_manifest.json) lists origins, byte counts and SHA-256 values for each archived Python file.

Model and evaluation sources retain their original bytes. The snapshot adds wrappers, metadata and documentation. YAML uses placeholders for machine paths. The OpenFly Stage 2 template restores run 607858's HRIS setting, four epochs and matching scheduler horizon, with no `max_train_steps` limit. Cluster scheduling scripts are external.

| Run | Base | Stage 1 | Stage 2 |
| --- | --- | --- | --- |
| AirVLN 611352 | 3 epochs, 5-epoch LR horizon, step 13563 | Planned 1 epoch, stopped at 1020, selected 500 | 4 epochs × 4521 updates, E3 at 13563 |
| OpenFly 607858 | 3 epochs, step 18849 | 6283 updates, selected 6000 | 4 epochs × 6283 updates, E3 at 18849 |

Each benchmark has its own weights and action mapping. These selection points come from the original runs. The AirVLN YAML retains the planned schedule. Early stopping was external.

The current frame uses 4 × 8 spatial groups to pool 256 tokens to 32. The history tokenizer uses eight attention heads and emits one token for each of up to 16 frames. HRIS uses a 16 → 32 → 1 temporal MLP and an unconstrained γ initialized to zero. Some legacy interfaces reference other model families whose implementations are outside the snapshot.
