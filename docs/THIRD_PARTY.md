**English** · [简体中文](THIRD_PARTY_zh.md)

# External dependencies and usage

This public snapshot includes project source and configuration templates. No additional license is granted here. Check upstream licenses and model and dataset terms before redistribution. Obtain permission from the rights holders for uses outside those terms.

| Component | What to prepare |
| --- | --- |
| PyTorch and torchvision | Matching GPU builds and CUDA libraries |
| Transformers, PEFT and Accelerate | Model loading, LoRA and device support |
| timm, Pillow, NumPy and einops | Vision and tensor processing |
| PyYAML, tqdm, h5py and pyarrow | Configuration, logs, caches and Parquet |
| FlashAttention 2 | A build compatible with CUDA and PyTorch |
| Prismatic and OpenVLA | Matching custom source, including `prismatic` and model-specific remote code |
| [OpenFly](https://github.com/SHAILAB-IPEC/OpenFly-Platform) | Authorized training data, simulator and evaluation protocol |
| AirVLN, AirSim and UE | Data, environments and matching Python clients |
| Prism-Qwen2.5-0.5B | External tokenizer, processor, model definition and initialization weights |

[Environment reference](environment.json) lists package metadata read from an available AirVLN environment. Compare it with your installation before choosing GPU wheels. The original training environment and all upstream commits could not be reconstructed. The training extra in `pyproject.toml` lists imports only. Install FlashAttention after installing matching PyTorch and CUDA components.

Supply TFDS indexes, cache provenance and checkpoint selection metadata separately. Missing selection records stop the loader. Review any model code before enabling remote code execution.
