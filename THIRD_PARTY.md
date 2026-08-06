# Third-party dependency inventory

ROOTS 源码仓库不 vendoring 或再分发下表依赖的源代码与二进制；安装时由 Python 包管理器从各自上游独立解析和获取。根目录 MIT License 只适用于 ROOTS 项目方有权许可的源码，不会替代或更改依赖自身的许可证。

下表依据 pyproject.toml 中的直接运行时依赖和 2026-08-06 的已安装发行版元数据整理。许可证族用于发布前兼容性筛查；具体版本的完整许可证文本、NOTICE、例外条款和传递依赖仍以上游发行包为准。

| 直接依赖 | 主要用途 | 上游许可证族 |
|---|---|---|
| numpy | 数值数组 | BSD-3-Clause |
| Pillow | 图片解码 | MIT-CMU / HPND 类宽松许可证 |
| PyYAML | 配置解析 | MIT |
| safetensors | 安全权重读取 | Apache-2.0 |
| scikit-image | HOG 与图像处理 | BSD-3-Clause |
| scipy | 聚类与距离计算 | BSD-3-Clause |
| timm | 视觉模型构建 | Apache-2.0 |
| torch | 张量与模型执行 | BSD-3-Clause |
| torchvision | 视觉变换 | BSD-3-Clause |
| tqdm | 进度显示 | MPL-2.0 AND MIT（上游元数据） |
| transformers | 视觉语言模型加载 | Apache-2.0 |
| huggingface-hub（可选） | 固定 revision 的资产下载 | Apache-2.0 |

这些直接依赖未发现要求将 ROOTS 自有源码改为 GPL 或 AGPL 的许可证。tqdm 作为未修改、未 vendoring 的独立依赖使用；再分发者仍须遵守其上游 MPL-2.0/MIT 条款。

## 发布者责任

每次创建正式 tag、容器或离线安装包前，应：

1. 从干净、固定平台的解析结果生成版本锁文件和 CycloneDX 或 SPDX SBOM。
2. 对完整传递依赖运行漏洞与许可证扫描，而不只检查本表。
3. 保存扫描工具、数据库时间、Python、操作系统、CUDA 和解析索引。
4. 若发行物捆绑任何依赖二进制，保留其 LICENSE、NOTICE、版权声明和必要的再分发文本。
5. 对依赖升级重新执行兼容性审查；本表不能替代特定发行物的法律审查。

## 外部模型和数据

模型权重、tokenizer、processor、数据、类别描述与 corpus 不是 Python 依赖，也不受本表覆盖。它们必须按照 weights/README.md、data/README.md 和 Hugging Face 仓库卡片分别完成来源、许可、哈希与再分发审查。
