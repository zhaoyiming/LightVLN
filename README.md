<h1 align="center">LightVLN</h1>

<p align="center"><strong>Efficient Aerial Vision-and-Language Navigation with Compact Memory and History-Guided Local Aggregation</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.05024"><img alt="Paper · arXiv" src="https://img.shields.io/badge/Paper-arXiv-ad3847?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/"><img alt="Project · Website" src="https://img.shields.io/badge/Project-Website-1f6596?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video"><img alt="Video · Full demo" src="https://img.shields.io/badge/Video-Full%20demo-087e75?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard"><img alt="Onboard · HIL" src="https://img.shields.io/badge/Onboard-HIL-674da3?style=flat-square" height="22"></a>
</p>

<p align="center"><strong>English</strong> · <a href="docs/README_zh.md">简体中文</a> &nbsp; &nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos">Navigation demos</a> &nbsp;·&nbsp; <a href="#campus-flythrough">Campus flythrough</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method">Method</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#results">Results</a></p>

<p align="center">
  <a href="https://arxiv.org/html/2610.05024v1/overview.png"><img src="https://arxiv.org/html/2610.05024v1/overview.png" alt="Figure 1 from the LightVLN paper" width="100%"></a>
</p>

<p align="center"><em>Figure 1 · Lightweight components, benchmarks and hardware-in-the-loop evaluation.</em></p>

LightVLN uses the instruction and observation history to pool 256 visual tokens into 32 for the current view. Each of the last 16 frames contributes one additional token.

## Navigation demos

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video">Watch full video</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos">Flight examples</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard">Onboard evaluation</a></p>

<details>
<summary>Method walkthrough</summary>

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method"><img src="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/assets/method-poster.png?v=first-frame" alt="Watch the LightVLN method walkthrough" width="820"></a></p>

</details>

## Campus flythrough

A 20-second tour of the simulated HKUST(GZ) campus along six scripted camera paths in Unreal Engine 5.5.4 and Cosys-AirSim.

<p align="center">
  <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-1080p.mp4"><img src="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus.webp" alt="Fly through the courtyard and under a glass skybridge, skim the river, cross the athletics field and fly between the residence halls." width="560"></a>
</p>

<p align="center">Download MP4 &nbsp; <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-1080p.mp4">1080p</a> &nbsp;·&nbsp; <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-720p.mp4">720p</a></p>

## Code snapshot

`pre-fix-20261002` preserves the implementation before subsequent fixes. It includes the model, data loaders, training and evaluation entry points, and AirVLN and OpenFly configurations. `aerial_openvla` is the original package name. Weights, datasets, trajectories, caches, logs, videos and third-party sources are external.

- [Snapshot validation](docs/VALIDATION.md)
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
