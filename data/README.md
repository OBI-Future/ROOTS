# Data contract

本目录只定义 ROOTS 的数据接口和空目录结构，不包含任何训练、验证、测试图片、描述文本、派生特征、映射或 corpus。

公开代码许可证不会自动覆盖放入本目录的内容。使用者负责确认自己有权处理数据，维护者在发布任何示例或数据集前必须完成来源和再分发授权审查。

## 目录结构

    data/
    ├── README.md
    ├── dataset/
    │   ├── train/
    │   │   ├── <class-name>/
    │   │   │   ├── image_001.png
    │   │   │   └── ...
    │   │   └── ...
    │   ├── val/
    │   │   └── <class-name>/
    │   └── test/
    │       └── <class-name>/
    ├── descriptions/
    │   └── class_descriptions.json
    ├── generated/
    │   ├── superclasses/
    │   └── corpus/
    └── runtime/
        └── corpus/

除 README.md 和 .gitkeep 外，这些路径中的文件都不应进入源码仓库。

## 输入数据约定

### 划分

- dataset/train、dataset/val 和 dataset/test 三个目录必须存在。
- 默认只从 train 生成类别特征和超类。
- val 和 test 不得用于选择超类数量、合并阈值或其他超参数，除非实验协议明确将其定义为验证过程。
- 正式评估前应检查同源拓片、同一字形裁剪、重复图和近重复图是否跨划分泄漏。
- 划分规则必须可复现，不能只发布已经拆分但无法追溯的目录。

### 类别

- train 下每个一级子目录代表一个细粒度类别。
- 目录名即类别名，区分 Unicode 字符和规范化形式。
- 类别名不能含半角冒号、全角冒号、换行或回车。
- 每个参与生成的类别至少有一张可读取图片。
- 使用发布的推理权重时，类别集合及顺序必须与权重的标签清单完全一致。
- 异体字、合文、缺字占位符和无法编码字符应在数据卡中定义，不要临时重命名。

corpus 生成器会把排序后的映射类别写入 labels.json，并记录 ordering_sha256；pipeline 按该显式顺序解释视觉模型输出。正式资产必须绑定这份标签表、排序规则和哈希，只比较 1771 这一数量无法发现语义错位。

### 图片

扫描器支持：

- BMP
- GIF
- JPEG
- PNG
- TIFF
- WebP

数据卡还应规定：

- 颜色空间和位深；
- 是否保留透明通道；
- 裁剪、旋转、反色、去噪和缩放规则；
- 损坏、多帧、极端长宽比和空白图片处理；
- 文件名是否具有语义；
- EXIF、XMP、缩略图和其他嵌入元数据的处理。

不要假定改扩展名就能清除元数据。

## 描述文件

可选的 descriptions/class_descriptions.json 是 UTF-8 JSON 对象：

    {
      "甲": "经过授权的类别描述。",
      "乙": "经过授权的类别描述。"
    }

要求：

- key 必须与类别名精确一致；
- value 应为非空文本；
- 记录每条描述的作者、来源和许可证；
- 不复制无授权的论文、字典、数据库或网页内容；
- 若描述由生成式模型辅助产生，应记录模型、版本、提示、人工复核和使用条款；
- 不包含个人信息、内部注释、访问凭据或未公开研究结论。

缺少自定义描述时，ROOTS 会使用超类成员关系生成结构化描述。

## 生成物

### generated/superclasses

计划包含：

- class_features.npz：每类中心特征、类别名和样本数；
- feature_metadata.json：特征方法、维度、图片尺寸和数据规模；
- superclass_mapping.json：类别到超类的映射、统计和合并记录；
- superclass_summary.csv：超类成员及样本数摘要。

这些文件虽然不直接包含图片，仍是原始数据的派生物，可能暴露：

- 完整类别词表；
- 类别频次和长尾结构；
- 超类成员关系；
- 数据规模；
- 特征表示；
- 导入的旧版或外部生成物中的本机绝对路径；当前生成器只记录相关输入文件的 basename。

在未确认派生物许可、隐私风险和路径清理前，不得公开。

### generated/corpus

计划包含：

- roots_corpus_group_NNN.txt；
- labels.json；
- corpus_manifest.json。

labels.json 保存 schema_version、有序 class_names 和 ordering_sha256，并在安装 corpus 时复制到 runtime/corpus。corpus 可能含第三方描述文本、内部标签体系和超类统计。它不是默认公开资产。

### runtime/corpus

这是推理时加载的已安装 corpus。它必须与视觉权重和标签清单属于同一发布版本。不要在运行目录中混放多个版本。

固定测试集合可以安装精简 corpus，但 `labels.json` 仍必须保存视觉模型的完整类别顺序。子集 `corpus_manifest.json` 必须明确声明 `coverage_mode: subset`、实际 `corpus_entry_count`、`visual_checkpoint_sha256`，以及包含 `split`、`sample_count` 和 `samples_manifest_sha256` 的 `sample_scope`。可选的 `coverage_labels_sha256` 按排序后的实际 corpus 类别逐行 UTF-8 编码并保留末尾换行计算。加载器会核对实际 checkpoint 哈希、条目数量和可选类别摘要，并拒绝 labels 中不存在的 corpus 类别。

子集只能用于它所绑定的测试样本清单；它不保证覆盖其他图片的视觉 Top-K。任一实际 Top-K 描述缺失都会使本地推理立即失败。完整数据集或任意输入推理必须安装完整 corpus。

安装前应运行：

    ./scripts/generate_superclasses.sh validate-corpus --mapping data/generated/superclasses/superclass_mapping.json --corpus data/generated/corpus

安装：

    ./scripts/generate_superclasses.sh install-corpus --mapping data/generated/superclasses/superclass_mapping.json --corpus data/generated/corpus --target data/runtime/corpus

只有确认要替换现有版本时才使用 --force-install。

## 数据卡发布门禁

任何公开数据或可下载数据说明至少应填写：

| 字段 | 要求 |
|---|---|
| 数据集名称与版本 | 稳定名称、语义版本或不可变 revision |
| 权利人和维护者 | 经确认的实体，不从文件名推测 |
| 原始来源 | 每个来源的持久链接、获取日期和版本 |
| 许可 | 精确许可证及再分发依据 |
| 样本数 | 各 split、类别和来源统计 |
| 收集过程 | 扫描、裁剪、标注和质量控制 |
| 划分 | 去重、近重复和同源材料隔离方法 |
| 预处理 | 可执行步骤和参数 |
| 标注 | 标注者、规范、分歧和审核 |
| 敏感性 | 个人信息、馆藏限制、文化和伦理风险 |
| 已知偏差 | 来源、年代、字形、清晰度和类别频次 |
| 允许用途 | 研究、商业、再分发和衍生物边界 |
| 内容哈希 | 可验证清单，但不得泄露受限路径 |
| 删除机制 | 权利或隐私问题的联系和版本撤回流程 |

发布门禁：

- [ ] 每个来源都存在可验证的授权或兼容许可证。
- [ ] 数据许可证与原始图像、标注、描述和派生物分别对应。
- [ ] 没有把“论文公开”或“网页可访问”误当成再分发许可。
- [ ] 已完成跨 split 精确和近重复检测。
- [ ] 已完成个人信息、EXIF、文件名和内部路径检查。
- [ ] 数据卡中的统计由发布包重新计算并复核。
- [ ] 下载归档和 Git/Hugging Face 历史不含撤回样本。
- [ ] 提供许可、隐私或撤回问题的有效联系渠道。

## 隐私和敏感信息

即使甲骨文字图像通常不是现代个人数据，也必须检查：

- 扫描设备或操作者写入的 EXIF；
- 文件名中的姓名、学号、馆藏编号或内部目录；
- 背景、标尺、标签纸和水印；
- 数据清单中的本机绝对路径；
- 描述文件中的私人通信或未公开研究结论；
- 访问日志和实验输出中的源路径。

本地 CLI 的 JSON 输出可能包含输入引用或路径。共享推理结果前应去除本机目录、馆藏内部编号和其他敏感文件名。

## 本地使用与 Git

本目录应由仓库级忽略规则保护，并在 CI 中使用发布白名单复核。仅有 .gitignore 仍可能被 git add -f 绕过。

发布前建议检查：

    git ls-files data

预期只出现 data/README.md 和各空目录的 .gitkeep。不要把命令输出中的私人路径粘贴到公开 Issue。

不要在本目录中放置指向外部数据的符号链接后打包仓库；归档工具可能跟随链接。数据最好保存在 Git 工作区之外，再通过明确的本地路径挂载。

## 示例数据

本仓库当前不提供示例图片。若未来添加，必须满足：

- 可公开再分发；
- 不来自正式 test split；
- 不包含个人信息或限制性元数据；
- 在数据卡中标明来源和许可证；
- 足以运行最小测试，但不会暗示正式指标；
- 内容和哈希经过发布复核。

在满足这些条件前，测试应继续使用代码生成的合成图片。
