**English** · [简体中文](VALIDATION_zh.md)

# Snapshot checks

The October 2026 CPU check used Python 3.12.14 and PyYAML 6.0.3. Run from the repository root.

```bash
python tools/repo_guard.py
python tools/validate_snapshot.py
python tools/materialize_configs.py --root /absolute/path/to/external/lightvln --output local_configs
```

The original audit matched the recorded SHA-256 values and sizes for 64 archived source files, parsed 67 Python files and validated seven YAML files against the training and evaluation schemas. The guard checks tracked paths, UTF-8, a 1 MiB per-file limit and common credential and local path patterns. Negative tests covered large files, weight paths, dummy credentials and symlinks.

Check that generated configs point to real external resources. The archived code retains four trailing spaces in `openvla_classifier.py` for source integrity. These tests do not load data or models, execute GPU training or evaluate closed-loop trajectories.
