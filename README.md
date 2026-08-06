# ROOTS

> Recognizing Oracle Bone Inscriptions via an Organized Tree Structure

ROOTS 是一个面向甲骨文单字图像研究的科研开源代码库，覆盖以下三个环节：

1. 从统一目录结构的数据集中提取类别中心特征，并通过层次聚类生成视觉超类。
2. 根据超类映射构建运行时 corpus。
3. 使用视觉分类器产生 Top-K 候选，再由视觉语言模型结合候选 corpus 完成单图识别。

本仓库发布本地推理、视觉超类生成、corpus 构建代码、配置模板、测试和空目录结构。训练与评估图片、派生特征、corpus、模型权重、运行日志和实验结果均不应提交到 Git。

> 当前源代码版本为 0.1.0，仓库许可证为 MIT License。完整模型推理和论文结果复现仍依赖尚未随本仓库发布的 Hugging Face 数据、权重、标签与 corpus 资产；在下方资产门禁完成前，本仓库不声明完整论文复现能力。

> 使用范围：本仓库只提供本地 CLI/Python 推理与超类生成，不提供 HTTP/API 服务、在线多用户部署、SLA 或商用运维能力。

## 完整复现与外部资产发布门禁

- [x] 在仓库根目录加入 MIT LICENSE，并在 pyproject.toml 中声明同一许可证。
- [x] 已由代码权利人确认本次 MIT 发布授权，并确认 LICENSE 中的版权声明准确。
- [ ] 完成第三方代码、基础模型、微调权重和数据来源的逐项许可证审查及 NOTICE。
- [ ] 将 Hugging Face 仓库 ID、不可变 revision、文件清单、大小和 SHA-256 写入 weights/README.md。
- [ ] 提供与视觉权重严格匹配的 1771 类标签集合、排序规则和版本校验。
- [ ] 完成数据卡：来源、授权、划分、去重、预处理、敏感信息检查和允许用途。
- [x] CITATION.cff 已记录软件实现者、版本、仓库 URL，以及 ROOTS 预印本作者和 DOI。
- [ ] 补充可复现实验协议和经核验的指标；当前仓库不声明任何论文结果或性能数字。
- [x] configs/inference.yaml、CLI 默认路径和本 README 的 data/weights 目录契约一致。
- [x] 在无私有资产的干净环境运行公开测试；有授权资产的集成测试仍应在隔离环境运行。
- [x] 使用发布白名单确认当前提交不含数据、权重、corpus、日志、缓存或绝对路径。

## 方法概览

    单字图像数据集
      -> 类别中心特征（HOG 或 deep）
      -> 层次聚类与小超类合并
      -> 类别到超类的映射及统计
      -> corpus 生成与校验
      -> 视觉分类器输出 1771 类分布和 Top-5
      -> 检索 Top-5 对应 corpus
      -> 视觉语言分类器输出最终类别

“超类生成”和“本地识别”使用不同的模型资产：

- HOG 超类生成不需要模型权重，适合检查完整数据与 corpus 流程。
- deep 超类生成需要 weights/superclass 下的特征提取权重。
- 单图识别需要视觉权重、视觉语言权重，以及与视觉标签集合完全一致的运行时 corpus。

HOG 与 deep 特征的聚类结果不能混用。不同权重版本、标签顺序或 corpus 版本也不能混用。

## 仓库结构

    .
    ├── configs/
    │   ├── assets.lock.example.json
    │   └── inference.yaml
    ├── data/
    │   ├── README.md
    │   ├── dataset/
    │   │   ├── train/
    │   │   ├── val/
    │   │   └── test/
    │   ├── descriptions/
    │   ├── generated/
    │   │   ├── superclasses/
    │   │   └── corpus/
    │   └── runtime/
    │       └── corpus/
    ├── weights/
    │   ├── README.md
    │   ├── superclass/
    │   └── inference/
    │       ├── visual/
    │       └── vl/
    ├── roots/
    ├── scripts/
    │   └── download_hf_assets.py
    ├── tests/
    ├── LICENSE
    ├── THIRD_PARTY.md
    ├── SECURITY.md
    ├── CONTRIBUTING.md
    └── CITATION.cff

空目录只通过 .gitkeep 保留。目录中的真实数据、生成物、corpus 和权重不属于代码发布内容。详细契约见 data/README.md 和 weights/README.md。

## 环境安装

计划支持 Linux、Python 3.10 及 NVIDIA CUDA GPU。HOG 流程和单元测试可在 CPU 上运行；完整 deep 生成和推理的已验证 GPU、CUDA、显存和磁盘要求仍是发布 TODO。

    git clone https://github.com/OBI-Future/ROOTS.git roots
    cd roots

    conda create -n roots python=3.10 -y
    conda activate roots
    python -m pip install --upgrade pip

先按照 PyTorch 官方说明安装与本机 CUDA 匹配的 torch 和 torchvision，再安装本项目：

    python -m pip install -e .

发布复现实验前必须记录并公开实际使用的 Python、PyTorch、CUDA、驱动和依赖锁文件。pyproject.toml 中的版本范围不能替代实验环境快照。

## 统一数据结构

输入数据必须遵循以下结构：

    data/dataset/
    ├── train/
    │   ├── 甲/
    │   │   ├── image_001.png
    │   │   └── image_002.png
    │   ├── 乙/
    │   └── ...
    ├── val/
    │   ├── 甲/
    │   └── ...
    └── test/
        ├── 甲/
        └── ...

- train、val、test 三个目录必须存在。
- 默认只使用 train 生成超类，避免把 val 或 test 信息用于聚类。
- train 下的一级目录名是细粒度类别名；每类至少需要一张可读取图片。
- 支持 BMP、GIF、JPEG、PNG、TIFF 和 WebP。
- 类别名不能包含中英文冒号或换行，因为 corpus 使用“类别:描述”格式。
- 使用发布的推理权重时，类别集合及其排序必须与该权重的标签清单完全一致。仅有相同类别数量并不足够。

数据授权、隐私和派生物规则见 data/README.md。

## 生成超类

### HOG：无需权重的公开流程

下面的命令使用 CPU 运行数据扫描、HOG 类别中心特征、层次聚类和 corpus 生成：

    ./scripts/generate_superclasses.sh generate --dataset data/dataset --output-root data/generated --feature-method hog --image-size 224 --device cpu --target-superclasses 80 --min-superclass-samples 100

target-superclasses 必须介于 2 和细粒度类别数之间。启用最小样本约束后，样本不足的超类会合并到距离最近的合格超类，最终数量可能小于目标值。对于小型流程测试，应相应降低两个数值。

HOG 仅用于公开的流程验证和基线实验，不能代替 deep 特征复现正式超类。

### Deep：需要经过审查的权重

将经过许可审核和校验的特征提取权重放在：

    weights/superclass/model.safetensors

然后运行：

    ./scripts/generate_superclasses.sh generate --dataset data/dataset --output-root data/generated --feature-method deep --feature-weight weights/superclass/model.safetensors --image-size 518 --batch-size 8 --device cuda:0 --target-superclasses 80 --min-superclass-samples 100

不要从未知来源加载 PyTorch checkpoint。下载地址、基础模型、许可证、revision 和 SHA-256 在正式发布前必须写入 weights/README.md。

### 生成物

    data/generated/
    ├── superclasses/
    │   ├── class_features.npz
    │   ├── feature_metadata.json
    │   ├── superclass_mapping.json
    │   └── superclass_summary.csv
    └── corpus/
        ├── roots_corpus_group_000.txt
        ├── roots_corpus_group_001.txt
        ├── labels.json
        └── corpus_manifest.json

这些文件包含类别名称、样本数、超类成员关系和派生特征，可能仍受原始数据许可或保密要求约束。当前生成器只记录相关输入文件的 basename；发布前仍应检查导入的旧版或外部生成物是否含本机绝对路径。

## 单独生成、校验和安装 corpus

可选的逐字描述文件是 UTF-8 JSON 对象：

    {
      "甲": "经过授权的甲字描述。",
      "乙": "经过授权的乙字描述。"
    }

建议保存为 data/descriptions/class_descriptions.json。描述文本也必须有明确的创建者和许可，不能直接复制无授权出版物或网页。

从已有映射生成 corpus：

    ./scripts/generate_superclasses.sh build-corpus --mapping data/generated/superclasses/superclass_mapping.json --corpus data/generated/corpus --descriptions data/descriptions/class_descriptions.json

不提供 descriptions 时，程序会根据超类成员关系生成结构化描述。

校验每个映射类别在 corpus 中恰好出现一次：

    ./scripts/generate_superclasses.sh validate-corpus --mapping data/generated/superclasses/superclass_mapping.json --corpus data/generated/corpus

安装到运行目录：

    ./scripts/generate_superclasses.sh install-corpus --mapping data/generated/superclasses/superclass_mapping.json --corpus data/generated/corpus --target data/runtime/corpus

若目标已有旧 corpus，只有在确认版本兼容且确实要替换时才使用 --force-install。

生成器会同时写出 labels.json，其中包含有序 class_names 和 ordering_sha256；安装命令会把它与 corpus_manifest.json 一并复制到运行目录。推理必须使用视觉权重训练时的同一标签顺序。

### 仅为固定测试样本安装精简 corpus

视觉分类器仍输出 1771 类，因此 `labels.json` 必须保留完整的 1771 个类别及其原始顺序，不能随 corpus 一起裁剪。对于一个固定、已审计的测试样本集合，可以只保留这些样本实际视觉 Top-K 候选所需的 corpus 行。当前 100 样本发布候选的 Top-5 并集为 438 类；最终数量必须根据最终样本清单和同一视觉权重重新计算，不能手工猜测。

精简 corpus 默认关闭。只有 `corpus_manifest.json` 使用 schema 1 并明确提供以下字段时，本地加载器才接受标签全集与 corpus 子集不相等：

```yaml
schema_version: 1
coverage_mode: subset
corpus_entry_count: 438
visual_checkpoint_sha256: <实际视觉模型文件的 64 位小写 SHA-256>
sample_scope:
  split: test
  sample_count: 100
  samples_manifest_sha256: <samples.jsonl 的 64 位小写 SHA-256>
coverage_labels_sha256: <可选；排序后的 corpus 类别逐行 UTF-8 编码并保留末尾换行的 SHA-256>
```

加载器会计算实际视觉 checkpoint 的 SHA-256，精确核对 `corpus_entry_count`，并拒绝任何不在完整 `labels.json` 中的 corpus 标签。`coverage_labels_sha256` 存在时也会与实际子集标签核对。`samples_manifest_sha256` 用于声明样本范围；发布者还必须通过下载清单或仓库 checksums 核对实际 `samples.jsonl` 文件。

这种精简资产只保证服务 manifest 声明的样本范围，不是通用 corpus。若任一新图片的实际 Top-K 类别不在子集中，`get`、prompt 构造和 pipeline 都会明确失败，而不会静默省略描述或让 VL 模型在不完整候选上继续推理。通用本地推理应使用 `coverage_mode: full` 的完整 corpus；生成器默认生成完整模式。

## 获取模型资产

本仓库不包含模型权重或数据资产。下载流程使用经过审查的 lockfile，分别固定 superclass、visual、VL 和 data 仓库的 40 字符 Hugging Face commit SHA。

先安装下载依赖并复制模板：

    python -m pip install -e '.[hf]'
    cp configs/assets.lock.example.json configs/assets.lock.json

维护者或获授权的使用者必须逐项替换 assets.lock.json 中的 TODO，并审核 repo_id、repo_type、revision、destination 和许可证。随后运行：

    python scripts/download_hf_assets.py --lock configs/assets.lock.json

> 发布门禁：示例 lockfile 中的值有意无效。维护者填入经许可审核的仓库 ID、固定 revision、文件布局和校验值前，下载器会拒绝执行。不要猜测资产来源，也不要把访问令牌写入 lockfile；私有仓库凭据应由 Hugging Face 登录状态或 HF_TOKEN 提供。

下载后应验证完整清单和 SHA-256，并确认以下目录完整：

    weights/
    ├── superclass/
    │   └── model.safetensors
    └── inference/
        ├── visual/
        │   └── model.safetensors
        └── vl/
            ├── config.json
            ├── model.safetensors
            ├── preprocessor_config.json
            ├── tokenizer.json
            ├── tokenizer_config.json
            └── 其余经清单确认的处理器文件

配置文件的发布版本应指向：

    assets:
      visual_checkpoint: "weights/inference/visual/model.safetensors"
      vl_checkpoint: "weights/inference/vl"
      corpus_dir: "data/runtime/corpus"

当前 configs/inference.yaml 使用上述路径。每个正式 tag 仍必须通过干净环境测试确认配置、下载 lock、标签和实际文件布局一致。

## 单图 CLI 推理

先校验已授权资产和 corpus：

    python scripts/validate_assets.py --config configs/inference.yaml

运行完整推理：

    ./scripts/run_inference.sh --image /path/to/oracle_character.png --device cuda:0 --output /tmp/roots-result.json

仅运行视觉 Top-5 和 corpus 检索，不加载视觉语言权重：

    ./scripts/run_inference.sh --image /path/to/oracle_character.png --device cuda:0 --visual-only

Python 调用：

    from roots import ROOTSPipeline

    pipeline = ROOTSPipeline.from_config("configs/inference.yaml", device="cuda:0")
    result = pipeline.predict("/path/to/oracle_character.png")
    print(result.prediction)
    print(result.visual_top5)

批量处理应复用同一个 ROOTSPipeline，避免重复加载权重。输出会包含输入引用、候选类别、概率、模型原始文本和耗时；请按敏感研究数据管理，不要直接提交到 Git。


## 测试

公开单元与合成流程测试：

    python -m unittest discover -s tests -v

公开 CI 不应下载私有数据或权重。需要真实资产的 validate_assets.py 和本地端到端推理测试应放在隔离的授权环境，并与公开 CI 分开标记。

源码提交应至少覆盖：

- 配置路径和标签顺序校验；
- HOG 合成数据端到端生成；
- corpus 重复、缺失和错组检查；
- 本地 CLI 对缺失、损坏或不支持图片的错误处理；
- visual-only 与完整视觉语言推理入口；
- 输出文件、输入引用和错误信息不泄露无关内部路径；
- 权重、标签清单和 corpus 的版本兼容性。

## 复现清单

当前仓库尚未发布论文指标。任何复现实验报告至少应同时记录：

- 代码 Git commit；
- 数据集来源、许可、版本、划分规则和内容哈希；
- 权重 Hugging Face 仓库及不可变 revision；
- 权重、标签清单和 corpus 的 SHA-256；
- 完整 inference.yaml 和超类生成命令；
- Python、依赖、PyTorch、CUDA、驱动和 GPU 型号；
- HOG 或 deep 模式、图像尺寸、batch size、linkage、metric、目标超类数和最小样本阈值；
- 评估脚本版本、指标定义、失败样本处理规则和多次运行策略。

在这些信息和经过核验的结果表补齐前，不应在 README 中添加准确率、速度、显存或优于基线的结论。

## 数据、隐私与预期用途

- 仅使用你有权处理和再分发的数据、描述文本及模型资产。
- 不要提交包含个人信息、未公开馆藏编号、内部目录、访问令牌或受限出版物内容的文件。
- 本地推理直接读取图片路径，JSON 输出可能保留输入引用；共享结果前应清理本机路径、内部编号和敏感元数据。
- 输出是研究模型的预测，不是权威释读、年代判断、真伪鉴定或文物决策依据。
- 若数据包含现代个人信息或其他敏感内容，本项目的默认流程并不构成合规匿名化方案。

## 局限性

- 当前任务限定为单字图像，不适用于整片甲骨、连续文本检测或释文排版。
- 推理权重与固定标签集合强绑定；新类别、异体字和未知类可能被强制映射到已有候选。
- 数据来源、成像条件、拓片质量和类别频次变化会造成域偏移。
- Top-K softmax 值未经独立校准时不应解释为真实置信度。
- corpus 描述可能继承来源文本的错误、偏见或许可限制。
- HOG 流程只验证软件链路，不代表 deep 模型结果。
- 本仓库不提供 HTTP/API 服务；远程、多用户或生产部署不在支持范围内。

## 许可

本仓库中经授权发布的项目源码依据根目录 MIT License 开源，版权声明为 Oracle Bone Inscription Processing with NeXT-Models。

MIT License 不自动覆盖：

- 原始或处理后的数据集；
- 类别描述和 corpus；
- 基础模型、预训练权重或微调权重；
- 第三方代码、文档、图像和出版物内容。

Python 直接依赖的许可证清单见 THIRD_PARTY.md。每项外部资产的许可和归属必须分别列在 data/README.md、weights/README.md 和适用的 NOTICE 中。

## 引用

CITATION.cff 已记录软件版本、仓库 URL 和以下预印本：

> Ziqi Li, Zijian Chen, Ziyi Yang, Zhiji Liu, Guangtao Zhai, and Tingzhu Chen. “ROOTS: Recognizing Oracle Bone Inscriptions via an Organized Tree Structure.” Research Square preprint, 2026. DOI: [10.21203/rs.3.rs-9733608/v1](https://doi.org/10.21203/rs.3.rs-9733608/v1).

公开预印本的作者贡献声明记载 Ziqi Li 完成代码实现，因此 CITATION.cff 将其列为当前软件作者。软件作者、论文作者与法律上的版权归属并非同一概念；LICENSE 中的版权声明仍须由权利人确认。

若使用了具体数据集、基础模型或第三方实现，还应分别引用它们的原始论文和仓库，不能只引用 ROOTS。

## 贡献与安全问题

贡献流程见 CONTRIBUTING.md。提交代码即表示贡献者确认有权提供该内容，并同意其按本仓库 MIT License 发布；数据、权重和第三方内容仍须分别审查。

安全问题请按照 SECURITY.md 私下报告，不要在公开 Issue 中粘贴漏洞细节、密钥、数据样本、模型权重或内部路径。
