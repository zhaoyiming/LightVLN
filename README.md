# LightVLN

**English** · [简体中文](docs/README_zh.md)

**Efficient Aerial Vision-and-Language Navigation with Compact Memory and History-Guided Local Aggregation**

[Paper](https://arxiv.org/abs/2610.05024)　·　[Project](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/)　·　[Full video](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video)　·　[Navigation demos](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos)　·　[Onboard tests](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard)

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method"><img src="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/assets/method-poster.png?v=first-frame" alt="Watch the LightVLN method walkthrough" width="820"></a></p>

LightVLN uses the instruction and observation history to pool 256 visual tokens into 32 for the current view. Each of the last 16 frames contributes one additional token.

## Code snapshot

`pre-fix-20261002` preserves the implementation before subsequent fixes. It includes the model, data loaders, training and evaluation entry points, and AirVLN and OpenFly configurations. `aerial_openvla` is the original package name. Weights, datasets, trajectories, caches, logs, videos and third-party sources are external.

- [Training and evaluation notes](docs/TRAINING.md)
- [Third-party dependencies](docs/THIRD_PARTY.md)
- [Provenance and stage configs](docs/PROVENANCE.md)
- [Known pre-fix issues and reproduction boundaries](docs/KNOWN_ISSUES.md)
- [Source SHA-256 manifest](docs/source_manifest.json)

## Installation and checks

Use Python 3.10+ and a Linux/CUDA training environment. Configure the original experiment dependencies from the third-party notes first.

```bash
python -m pip install -e . --no-deps
python tools/repo_guard.py
python tools/validate_snapshot.py
```

`/external/lightvln` in the configs is a path to be replaced. Data is not downloaded automatically. Machine-specific configs can be generated with:

```bash
python tools/materialize_configs.py --root /absolute/path/to/external/lightvln --output local_configs
```

`local_configs/` is Git-ignored. Data and weights should be placed outside the repository. The checks validate source files and configurations. GPU training and closed-loop evaluation have not been repeated on this snapshot.

Enable the [pre-commit check](.githooks/pre-commit) with `git config core.hooksPath .githooks` to flag unexpected paths, large files, binaries and common credential formats. Review changes manually as well.
