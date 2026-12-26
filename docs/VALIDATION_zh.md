[English](VALIDATION.md) · **简体中文**

# 快照检查记录

2026-10-02，本地使用 Python 3.12.14 / PyYAML 6.0.3 进行 CPU 静态检查：

- 64 份归档源码 SHA-256 和字节数一致。
- 67 份 Python 文件语法解析通过。
- 7 份 YAML 通过归档 TrainConfig/EvalConfig 严格字段解析。
- 文件白名单、UTF-8、单文件 1 MiB 上限及常见凭据/个人路径扫描通过。
- 检查器拒绝大文件、权重路径、模拟凭据和 symlink 的测试通过。
- 路径模板生成正常；数据/权重被 gitignore 排除，data 源码未被排除。
- 新增包装文件通过 whitespace 检查。归档 `openvla_classifier.py` 原有 4 处行尾空格保留，以确保源码哈希不变。

没有运行 GPU 训练、模型加载、数据读取或闭环评估。依赖清单未锁定到原训练环境；这些检查不构成训练/评估可复现性证明。
