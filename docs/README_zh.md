# LightVLN

[English](../README.md) · **简体中文**

**面向空中视觉语言导航的紧凑记忆与历史引导局部聚合**

[论文](https://arxiv.org/abs/2610.05024)　·　[项目主页](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/)　·　[完整视频](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video)　·　[导航演示](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos)　·　[机载测试](https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard)

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method"><img src="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/assets/method-poster.png?v=first-frame" alt="点击查看导航方法演示" width="820"></a></p>

LightVLN 根据指令和历史观测，将当前画面的 256 个视觉 token 聚合为 32 个。每个历史帧只保留一个 token，最多保留 16 帧。

## 代码快照

`pre-fix-20261002` 保留后续修复前的实现，方便追溯对比。包含模型、数据加载器、训练与评估入口及 AirVLN / OpenFly 配置。`aerial_openvla` 是历史包名。权重、训练数据、轨迹、缓存、日志、视频及第三方源码需另行准备。

- [训练与评估说明](TRAINING.md)
- [第三方依赖](THIRD_PARTY.md)
- [来源与阶段配置](PROVENANCE.md)
- [修复前已知问题与复现边界](KNOWN_ISSUES.md)
- [源码 SHA-256 清单](source_manifest.json)

## 安装与检查

使用 Python 3.10+、Linux/CUDA 训练环境。先按第三方说明配置原实验依赖。

```bash
python -m pip install -e . --no-deps
python tools/repo_guard.py
python tools/validate_snapshot.py
```

配置中的 `/external/lightvln` 是待替换路径，不会自动下载数据。可以生成机器专用配置：

```bash
python tools/materialize_configs.py --root /absolute/path/to/external/lightvln --output local_configs
```

`local_configs/` 被 Git 忽略。数据和权重应放在仓库外。此快照仅做静态源码/配置验证，未在此快照重新运行 GPU 训练或闭环评估；不能把归档当作已重新验证的实验结果。

提交前可用 `git config core.hooksPath .githooks` 启用[文件检查](../.githooks/pre-commit)，检查非白名单路径、文件大小、二进制内容和常见凭据格式。提交前仍需人工复核。
