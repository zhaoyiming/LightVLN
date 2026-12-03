**English** | [中文](README_zh.md)

# LightVLN — Pre-fix code snapshot

[Project website](https://lightvln-aerial-navigation.warmgame4.chatgpt.site)

Version: `pre-fix-20261002`. This is a private archive of LightVLN Local Weighted32 + Native1T H16 + history-conditioned instruction-selection residual, for traceable comparison before and after later fixes.

It keeps the model, data loading, and training and evaluation base code, along with the AirVLN/OpenFly configs. **It does not include model weights, training data, trajectories, caches, logs, videos, or third-party source code.** `aerial_openvla` is the historical package name.

- [Training and evaluation notes](docs/TRAINING.md)
- [Third-party dependencies](docs/THIRD_PARTY.md)
- [Provenance and stage configs](docs/PROVENANCE.md)
- [Known pre-fix issues and reproduction boundaries](docs/KNOWN_ISSUES.md)
- [Source SHA-256 manifest](docs/source_manifest.json)

## Installation and checks

Use Python 3.10+ and a Linux/CUDA training environment; configure the original experiment dependencies from the third-party notes first.

```bash
python -m pip install -e . --no-deps
python tools/repo_guard.py
python tools/validate_snapshot.py
```

`/external/lightvln` in the configs is a path to be replaced; data is not downloaded automatically. Machine-specific configs can be generated with:

```bash
python tools/materialize_configs.py --root /absolute/path/to/external/lightvln --output local_configs
```

`local_configs/` is Git-ignored. Data and weights should be placed outside the repository. The new repository only does static source/config validation and did not rerun GPU training or closed-loop evaluation on this snapshot; the archive must not be treated as re-validated experimental results.

Before committing, the file check can be enabled with `git config core.hooksPath .githooks`. The check rejects non-allowlisted paths, large files, binaries, and common credential formats; it cannot replace human review.
