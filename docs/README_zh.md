<h1 align="center">LightVLN</h1>

<p align="center"><strong>面向空中视觉语言导航的紧凑记忆与历史引导局部聚合</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.05024"><img alt="Paper · arXiv" src="https://img.shields.io/badge/Paper-arXiv-ad3847?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/"><img alt="Project · Website" src="https://img.shields.io/badge/Project-Website-1f6596?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video"><img alt="Video · Full demo" src="https://img.shields.io/badge/Video-Full%20demo-087e75?style=flat-square" height="22"></a>
  <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard"><img alt="Onboard · HIL" src="https://img.shields.io/badge/Onboard-HIL-674da3?style=flat-square" height="22"></a>
</p>

<p align="center"><a href="../README.md">English</a> · <strong>简体中文</strong> &nbsp; &nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos">导航演示</a> &nbsp;·&nbsp; <a href="#校园穿梭">校园穿梭</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method">方法讲解</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#results">实验结果</a></p>

<p align="center">
  <a href="https://arxiv.org/html/2610.05024v1/overview.png"><img src="https://arxiv.org/html/2610.05024v1/overview.png" alt="LightVLN 论文图 1" width="100%"></a>
</p>

<p align="center"><em>图 1 · 轻量化设计、评测基准与机载硬件在环评估。</em></p>

LightVLN 根据指令和历史观测，将当前画面的 256 个视觉 token 聚合为 32 个。每个历史帧只保留一个 token，最多保留 16 帧。

## 导航演示

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#full-video">完整视频</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#demos">飞行示例</a> &nbsp;·&nbsp; <a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#onboard">机载评测</a></p>

<details>
<summary>方法视频预览</summary>

<p align="center"><a href="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/#method"><img src="https://lightvln-aerial-navigation.warmgame4.chatgpt.site/assets/method-poster.png?v=first-frame" alt="点击查看导航方法演示" width="820"></a></p>

</details>

## 校园穿梭

这段 20 秒的视频在 UE 5.5.4 和 Cosys-AirSim 中沿六段预设航线拍摄，展示香港科技大学（广州）的校园仿真环境。

<p align="center">
  <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-1080p.mp4"><img src="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus.webp" alt="穿过庭院和玻璃连廊，沿河越桥，掠过田径场和宿舍区，最后升高俯瞰校园。" width="560"></a>
</p>

<p align="center">下载 MP4 &nbsp; <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-1080p.mp4">1080p</a> &nbsp;·&nbsp; <a href="https://github.com/zhaoyiming/LightVLN/releases/download/campus-flythrough/hkustgz-campus-720p.mp4">720p</a></p>

## 代码快照

`pre-fix-20261002` 保留后续修复前的实现，方便追溯对比。包含模型、数据加载器、训练与评估入口及 AirVLN / OpenFly 配置。`aerial_openvla` 是历史包名。权重、训练数据、轨迹、缓存、日志、视频及第三方源码需另行准备。

- [快照检查记录](VALIDATION_zh.md)
- [训练与评估说明](TRAINING_zh.md)
- [第三方依赖](THIRD_PARTY_zh.md)
- [来源与阶段配置](PROVENANCE_zh.md)
- [修复前已知问题与复现边界](KNOWN_ISSUES_zh.md)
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
