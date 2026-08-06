# Model weights contract

本目录只定义 ROOTS 模型资产的本地布局，不包含任何权重。源代码公开不代表模型权重已经获得相同许可证。

> 发布门禁：维护者填入经过审核的 Hugging Face 仓库、不可变 revision、完整文件清单、SHA-256、基础模型和许可证前，本目录不能被描述为可自动下载或可再分发。

## 目录结构

    weights/
    ├── README.md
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
            └── 其余经清单确认的处理器和分词器文件

除 README.md 和 .gitkeep 外，真实资产不应提交到源码仓库。

## 资产角色

### superclass/model.safetensors

用于 deep 超类生成中的类别中心特征提取。它不参与本地最终分类。

当前实现要求：

- 与代码中声明的特征提取架构兼容；
- 输入尺寸为 518；
- 输出特征维度与聚类流程兼容；
- 使用者显式选择 CUDA 设备；
- 文件来自受信任来源并通过哈希校验。

基础模型、训练来源和许可证仍是发布 TODO，未经审查不得称为 ROOTS 自有 MIT 权重或私有权重。

### inference/visual/model.safetensors

用于本地视觉候选阶段，输出固定标签集合上的概率和 Top-K。

该权重与以下资产共同构成一个不可拆分的兼容版本：

- 视觉模型架构和预处理参数；
- 类别数量；
- 精确标签集合；
- 标签索引顺序；
- 运行时 corpus；
- 配置文件。

仅验证输出维度为 1771 不足以确认语义兼容。

### inference/vl

视觉语言分类器目录应包含模型、processor、tokenizer 和生成配置。不能只替换 model.safetensors 而保留另一版本的配置文件。

公开运行时固定使用 trust_remote_code=False，资产校验还会拒绝 VL 目录中的 Python 文件。模型配置、tokenizer 和 processor 仍属于供应链，必须与权重一起审核；不得为适配未知资产而重新开启远程代码执行。

## Hugging Face lockfile 下载

ROOTS 使用单一 lockfile 分别固定 superclass、visual、VL 和 data 资产，不使用单仓浮动下载命令。

安装下载依赖并复制模板：

    python -m pip install -e '.[hf]'
    cp configs/assets.lock.example.json configs/assets.lock.json

逐项审核并替换 assets.lock.json 中的 TODO：

- repo_id 必须是经确认的 organization/repository；
- repo_type 必须是 model 或 dataset；
- revision 必须是不可变的 40 字符 commit SHA；
- destination 必须保持为下载器允许的固定目录；
- 每项许可证和访问条件必须另有记录。

然后运行：

    python scripts/download_hf_assets.py --lock configs/assets.lock.json

下载器会拒绝未解析的 repo ID、非 commit revision、未知资产和逃逸项目目录的目标路径。认证交给 Hugging Face 登录状态或 HF_TOKEN；不要在命令行或 lockfile 中写 token。

不要使用 main、latest、浮动 tag 或无法验证的网盘链接作为复现来源。

> 示例 lockfile 的 TODO 有意不可执行。不要猜测仓库 ID，也不要降低校验来绕过发布门禁。

## 配置契约

当前 configs/inference.yaml 包含：

    runtime:
      device: "cuda:0"

    assets:
      visual_checkpoint: "weights/inference/visual/model.safetensors"
      vl_checkpoint: "weights/inference/vl"
      corpus_dir: "data/runtime/corpus"

资产路径相对于 ROOTS_HOME 解析；源码脚本会把它设为项目根目录，wheel 或其他本地安装方式应显式设置为包含 weights 和 data 的运行根目录。不要把个人主目录、集群挂载点或 Hugging Face cache 绝对路径提交到公开配置。

deep 超类生成权重通过 CLI 独立指定：

    ./scripts/generate_superclasses.sh generate --dataset data/dataset --output-root data/generated --feature-method deep --feature-weight weights/superclass/model.safetensors --image-size 518 --device cuda:0

## 标签顺序

超类 corpus 生成器会写出版本化 data/generated/corpus/labels.json，并在安装时复制到 data/runtime/corpus。数组位置就是视觉模型输出索引。

labels.json 包含：

- schema_version；
- 有序 class_names；
- ordering_sha256。

正式资产还应记录：

- label_schema_version；
- 类别总数；
- 标签文件 SHA-256；
- Unicode 规范化策略；
- 训练代码使用的索引构建方法和排序规则；
- 与 corpus manifest 的绑定版本。

资产校验必须比较标签内容和顺序，不能只比较数量。

若运行时 corpus 为固定测试集合的子集，`labels.json` 仍须包含视觉模型的全部类别；不得压缩视觉输出索引。子集 manifest 必须记录实际 `visual_checkpoint_sha256`，加载器会对 checkpoint 文件重新计算 SHA-256 后再接受 corpus。只复制同名权重文件或只核对输出维度不足以证明兼容。子集缺少任一实际 Top-K 类别时，本地 pipeline 会中止；任意输入推理应使用完整 corpus。

## 完整性清单

正式权重发布应提供机器可读清单，至少包含：

| 字段 | 说明 |
|---|---|
| path | 相对于 weights 的文件路径 |
| size | 精确字节数 |
| sha256 | 文件 SHA-256 |
| artifact_version | ROOTS 资产版本 |
| hf_repo | Hugging Face 仓库 |
| hf_revision | 不可变 commit SHA |
| role | superclass、visual 或 vl |
| upstream | 基础模型和官方来源 |
| license | 该文件适用的许可证 |
| modified | 是否由项目训练或修改 |

不要只校验三个大文件。VL 目录中的 tokenizer、processor 和配置同样会影响结果及安全性；公开资产目录不得包含自定义 Python。

下载后，在受控环境使用项目提供并经过审查的清单校验工具。当前仓库尚未提供最终清单，因此 README 不给出会产生虚假成功的 sha256sum 示例。

## 许可矩阵

正式发布必须将每项资产单独填写：

| 资产 | 基础模型 | 上游许可证 | ROOTS 修改 | 权重许可证 | 可再分发 | 归属/NOTICE |
|---|---|---|---|---|---|---|
| 超类生成权重 | TODO | TODO | TODO | TODO | TODO | TODO |
| 视觉分类权重 | TODO | TODO | TODO | TODO | TODO | TODO |
| VL 权重 | TODO | TODO | TODO | TODO | TODO | TODO |
| tokenizer/processor | TODO | TODO | TODO | TODO | TODO | TODO |

门禁规则：

- 不得把代码 LICENSE 自动套用到权重。
- 不得把上游模型卡中的许可证改写成项目许可证。
- 非商用、研究用途或需申请访问的资产不能称为开放源代码权重。
- 微调或格式转换不一定消除上游限制。
- 必须保留上游要求的 LICENSE、NOTICE、归属、修改说明和使用限制。
- 如果权利不允许再分发，只能提供合法获取说明和兼容性校验，不能镜像文件。

## 安全加载

只加载经过验证的模型目录：

- 不允许输入图片、corpus 或普通 CLI 参数选择任意 checkpoint 路径；
- 不自动搜索任意 cache；
- 首次检查新资产时禁用网络并使用低权限账户；
- 保持 trust_remote_code=False，并拒绝 auto_map、自定义 Python 和动态导入；
- 优先使用 safetensors；
- 对 PyTorch 文件要求 weights_only；
- 在 CI 中扫描异常大文件、符号链接和路径穿越；
- 记录下载者、时间、repo revision 和验证结果。

如果校验失败、文件数量异常或目录中出现未列出的可执行代码，应停止加载，而不是使用 strict=false 或忽略警告继续运行。

## 版本兼容

建议资产版本包含：

    roots-assets-<major>.<minor>.<patch>

major 应在以下任一变化时递增：

- 标签集合或顺序改变；
- 视觉或 VL 架构改变；
- corpus schema 改变；
- 预处理归一化或图片尺寸改变；
- 不再向后兼容的 tokenizer 或 processor 变化。

每次推理响应或复现实验记录应能追溯代码 commit、配置、资产版本和 corpus 版本。不要仅以文件名判断版本。

## Git 和缓存

发布前检查：

    git ls-files weights

预期只出现 weights/README.md 和空目录的 .gitkeep。还应检查 Git 历史、LFS、临时 pack 和发布归档，而不仅是工作树。

不要：

- 使用 git add -f 提交权重；
- 把 Hugging Face cache 放在仓库内；
- 提交软链接到本机 cache；
- 把 optimizer、训练状态或临时转换文件混入推理包；
- 在 Issue 中上传“用于复现”的权重片段。

## 发布门禁

- [ ] 所有 TODO 已由权利人或维护者核验后替换。
- [ ] HF repo 和 revision 可从干净环境访问。
- [ ] 完整清单和 SHA-256 验证通过。
- [ ] 标签内容、顺序和 corpus 绑定验证通过。
- [ ] 每项上游和权重许可证已复核。
- [ ] 所需 LICENSE、NOTICE、模型卡和修改声明完整。
- [ ] 模型目录的可执行代码已安全审查。
- [ ] 资产未进入源码 Git 历史或归档。
- [ ] 已记录目标硬件、依赖和加载资源要求。
- [ ] 撤回或替换有问题资产的流程已建立。
