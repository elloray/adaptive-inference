# Adaptive 的 40 项能力与验收边界

新增的 `Prefill.schedule` 用累积就绪行数、已有入口宽度和容量表达前缀依赖。只在调用者确认因果掩码及对齐覆盖语义后才允许把尾部填充提前。调度器的配对比较适用于所有 `Workload`。Qwen3-ASR 的分段编码、词表、终止条件和输入绑定留在语音适配器内。[当前实验](RESULTS.zh.md)分别检验候选执行、计划选择和在线反馈。

应用只传入支持的模型、目标和请求。框架能做多细的调度，取决于它能看到哪些数据依赖和合法执行边界。原生层在 `Sources/AdaptiveInference/`，校验用的模型生成器和外部功率计在 `experiments/`。通过正确性验收的能力仍需由目标工作负载独立证明收益。

- **入口**表示 `Adaptive.load`、`Adaptive.calibrate` 或 CLI 已接通。
- **组件**表示公开 Swift API 可供导入器或应用组合。它不会被强行用于不兼容的模型。
- **实验**表示有真实独立运行和校验工具，发布的运行时只接收已经生成和合格的资产。
- 最右栏按测试函数名或可复现的实验列出证据。下文的“GPU / ANE 偏好”只代表提交给系统的偏好。CPU 算子、MPS 和 Metal 着色器是独立的原生实现。

## 编码器和解码器的联合调度

[双阶段模型包](ENCODER-DECODER.md)把语义写入模型。编码结果既可以作为解码前缀，也可以作为每步读取的只读 K/V。框架为一次请求共同选择编码、预填和逐步解码的实现。先估算编码一次的开销、连接处的布局和传输、逐步读取的成本，以及解码状态的驻留空间。预计调用次数足以摊销准备开销时，才用合成数据对照完整请求。没有可靠功率数据时明确按延迟决策。

未给定解码长度时，流式入口只接受单独测过的多长度计划。源长度和预填游标都要匹配，参与比较的路线需要在每个长度上先独立通过校验，再按流式调用顺序计时。没有计划且允许自动检查时，从一步开始估算，后续只用已结束会话的长度做预测。

语音适配器使用现有导出边界。自动计划 `speech-v4` 联合比较编码偏好、解码偏好与预填策略。同一条语音的可变状态始终由同一个解码器持有。需要复用 `speech-v3` 时显式指定原解码偏好。本轮未重新评测真实语音模型。设备偏好、框架可见的共享缓冲区和逻辑字节数都不能证明具体算子归属或物理零拷贝。

## 共享专家与路由专家

[MoE 节点](MOE.md)允许 Swift 计算图和可编辑清单显式声明共享专家、路由专家和门控规则。框架为同一模型生成 CPU、整层 GPU 和共享专家偏好 ANE、路由专家用 Metal 的并行候选。预填充可以并行，单步解码可以回到整层 GPU，KV 状态保留在原来的执行器上。

两路读取同一份共享输入。系统忽略输出 backing 时会记录额外复制。选择并行方案前要覆盖路由、特化、布局转换、同步及合并开销，并通过与 CPU、整层 GPU 的配对比较。没有可靠功率数据时按延迟决策。未对任意裸权重自动恢复专家语义，也未验证设备实际重叠、物理零拷贝、延迟或能耗收益。

## 通用计算图分支的进展

本轮在 Apple M4、macOS 27.0.1 上构建了 Release 命令行工具，运行了 Swift 测试和合成模型的设备检查。验证范围包括可编辑图、共享专家与路由专家、编码与解码的联合调度、显式和原生 KV 状态。未重跑真实语音模型、延迟或功耗基准。已有语音实验不能证明新路径更快或更省电。

32 个提示位置的 `gated` 解码图暴露了设备偏好之间的数值差异。固定 CPU 相对独立 FP32 参考的 L2 误差为 0.00571，超过 0.005。系统偏好切换到 CPU 的一次解码相对系统偏好的误差为 0.00662。调度器在自动比较时拒绝了这个 CPU 候选。系统偏好与 GPU 偏好来回切换通过逐步检查。这个结果只适用于本次模型、输入和运行环境。

- 张量模型共用 `model.call(inputs)` 和 `model.stream()`。应用传入模型公开的命名张量。框架能推断唯一入口时无需指定函数名。多入口无法消歧时仍需指定调用契约。
- 对[受支持的 ONNX 和声明式图](EDITABLE.md)，入口读取命名输入、布局、参数和依赖。ONNX 支持图与权重分文件保存，同一权重文件在一次导入中只读一次，内容变更会使旧计划失效。含 `Gather` 查表的图可直接传入 Int32 或 Int64 索引。框架按算子用途区分索引和由会话管理的位置。可见的时序卷积、RNN、GRU、LSTM、累加和因果注意力都由同一套 Swift IR 描述。动态长度且不会读到未来行的有状态图可生成[流式会话](STREAMING.md)。ONNX 的成对历史端口必须通过类型、布局与读写关系检查。部分显式转换的半精度和常量反量化权重在导入时展开，按 Float32 计费和计算。
- 每个可见的因果注意力节点按实际 KV 头数生成独立缓存。滑动窗口只保留有效历史。CPU 采用分页，Metal 可用私有缓冲区。预填与解码可选择不同的无状态计算段，每次写入由一个设备完成，符合条件的开放式会话可在两次写入之间迁移。发生部分写入后不会切换设备重放。已知解码步数按完整请求校准。长提示可分块，完整请求的长度受输入输出、状态和可用内存约束。基线和候选都要逐行对照一次性前向计算。未知长度不复用只验证了预填的计划。未指定容量和步数的会话可按预算扩容，CPU 保留分页，Metal 在原设备上分开复制 K、V。已填满的滑动窗口不再增长。
- 同一提示形状有至少两种正续写长度的校准批次时，先取各长度都合格的候选，再独立测量不预告步数的交互请求。`decision.continuationMix` 保留长度和两组样本数。该估计适用于样本组合，不能预知单次实际生成长度。证据不足时开放式请求仍使用基线。
- 支持的 Qwen2、Qwen3、Llama 和 Mistral 稠密配置共用同一计算图和状态编译器。分词、嵌入与最终词表投影留在模型适配层。自定义架构、量化稠密权重和缩放 RoPE 仍需额外支持。
- 设备段之间可复用共享缓冲区，按需变换布局。`receipt.residency` 和 `session.status` 记录框架可见的逻辑字节和回读。不能据此推断 ANE 占比、总线流量或底层调度次数。
- 对封装的 Core AI 资产，`nativeSession` 能按公开的状态描述绑定和隔离缓冲区。模型提供 `adaptive.sequence` 声明时，`sequenceSession()` 可直接接管反馈，`call(.recurrent(prefill:decode:))` 可按完整请求校准和选择设备偏好。只有一个有可见输出的原生可变函数时，可自动重复调用并管理原生状态。多入口的交互调用可根据唯一匹配的输入和状态签名确定函数。完整请求和交互会话共用一份[自动推断的端口关系](COREAI-INFERENCE.md#feedback)。能识别成对的历史输入和更新输出、分层 K/V、只读提示和部分匿名动态反馈。`promptLinks` 可单独指定预填阶段的输出名。遇到多个可行映射时保留原始调用，由应用明确指定。内部算子不可见时，无法自动重写或重新切分。
- [Core ML 模型](STREAMING.md#core-ml-models)可以从 `.mlmodel`、`.mlpackage`、`.mlmodelc` 导入默认函数。当前只接收命名多维数组。交互会话独占 `MLState`，完整请求可按输入形状和解码步数比较设备配置。`inspect` 展示系统暴露的算子、设备建议和相对成本。这些估计不参与实测计划，封装的计算图也不能任意重切。

## 跨设备布局和阶段调度

- 可编辑图能生成行优先和通道优先两种 GPU 子图。选择通道优先时，符合条件的 Core ML 和 MPSGraph 子图可复用同一个 `MTLBuffer`。可从 [residency](STREAMING.md#gpu-and-neural-engine-handoffs) 区分直接交接、显式转置和输出补拷贝。系统框架内部是否搬运数据仍不可见。
- 在流式图中，`+metal-strided` 候选可直接读取不同布局的 Q、K、V。当前块算完后，再把新 K、V 写入本会话的私有历史。原来的行优先路径继续参与比较。估算会考虑省下的转置、同步等待和跨步读取开销。
- 封装的 Core AI 会话可在同一模型的两个已关联入口间[更换设备偏好](STREAMING.md#different-owners-for-the-first-entry-and-continuation)。框架先独立复核整段请求，在第一次实际解码时重新核对形状、历史长度、交接成本和内存余量。保留整段使用同一偏好的对照。它不依赖特定模型名或入口名。
- 编码结果和显式 KV 快照只在同一会话内作为只读输入转交。目标布局不匹配时需要拷贝，原生可变缓存始终隔离。估算区分一次性交接、后续逐步读取和下一次写入的预留。当前包面向 macOS，Mac 结果不能用作 iPhone 的计划。

## 无校准数据时的整图和切分决策

- 可见图的 `forward` 路径按输入形状和设备能力估算整图及切分开销。单次 MPS 投影与编译后子图按各自的真实调用边界计费，分别计算权重打包、提交等待、布局转换、激活读回和特化复用。`estimate` 命令可只读查看建议。
- 保留先走基线的策略。相同形状至少有三次基线耗时，且预计复用足以摊销检查成本时，才对一个候选做两组生成输入的数值检查。实际请求不参与重算。检查可能增加一次请求的等待时间。三次候选耗时的中位数没有比基线好 3% 以上时退回基线。
- 估算分数没有时间或能耗单位。启发式系数未经实机验证。没有功率数据时继续明确回退到延迟策略。已有计划、冻结模式、禁用学习、正在采集样本、打开失败或校准失败均不能借估算绕过原先的安全约束。
- [有状态解码和文本生成](STREAMING.md#forecasting-a-fresh-sequence)按提示分块、尾块、逐步解码和词表输出分别估算。状态占用区分 KV 头数、分页对齐、滑动窗口和非 KV 状态。激活搬运、布局转换和执行器同步单独计费。可复用已编译代码，每个会话独占状态。
- [未知生成长度](STREAMING.md#adapting-to-an-unknown-horizon)按提示形状和容量统计最近 16 次完成长度。每次收到下一步时，只看此前还能继续的记录。至少有三条时，取剩余步数的下四分位数。文本提前结束会修正预计工作量，仍按上限预留状态。已指定步数的交互会话继续使用原有策略。
- 单流 FP32 图可以在 CPU 分页存储与 Metal 私有缓冲之间一起搬运 KV、卷积历史、累加器及 RNN、GRU、LSTM 状态。保留有效槽位、滑动窗口、绝对位置与环形缓冲的顺序。在容量边界先判断是否迁移，符合条件时直接按目标容量复制一次。`logicalBytes` 表示本次复制量，`projectedBytes` 用于估算后续读取。先用两组合成输入检查往返后的逐步输出，文本还检查完整前缀的 logits 和贪心词元。
- [封装 Core AI 模型选路](STREAMING.md#program-selection-without-samples)覆盖单个资产与已声明等价的模型族。默认动态策略下，没有计划和样本时先走参考路线。同一输入类别至少完成三次后，框架才可能比较四轮合成输入。每一步都核对公开输出，动态输出需要同一类别下可重复的实际形状。整数按原位宽精确比较。`boundaryOnly` 仍只表示描述符可见的成本。
- [可编辑图的整数范围](EDITABLE.md#indexed-inputs)从 Gather 的所有读者取交集。ONNX 导入会反向追踪 Identity、Int32 与 Int64 的精确转换，以及同类型标量常量加、减、乘。每一步都要满足原位宽，依赖溢出或截断的输入会被拒绝。`inspect` 中的 `editable.indexRanges` 是调用者能传的闭区间。例如三行表读取 `id - 5`，外部可传 `2...7`。读取 `2 * id + 1` 时可传 `-2...0`。多条路径可有不同系数和偏移。三行表同时读取 `id - 2` 和 `id`，调用方仍只传一个 ID，合法值为 `-1...2`。不同表达式在内部单独打包，查表前的整数切片避开可能降精度的 ANE 区域。
- [封装图的输入推断](STREAMING.md#providing-safe-input-domains)只用于生成比较数据。公开接口足以证明角色时，可从查表各维尺寸推断多维索引范围，也能确定一部分形状向量、广播目标、重复次数和轴顺序。`decision.programTrial?.inferredIntegerInputs` 记录依据和安全子集。模型自带的词表大小或词嵌入矩阵行数，配合匹配的整数输入和输出接口，可限定合成 token 的范围。输出宽度、端口名称、历史输入均不能单独证明词表大小。不会把该范围套到位置或掩码上。缺少证据时沿用参考路线。模型可内置 `adaptive.probes`，应用可通过 `LoadOptions.programProbes` 提供显式规则。
- [动态状态](STREAMING.md#bounded-dynamic-state)按实际预填输出绑定显式反馈和只读提示，调用者无需声明这些槽位的完整大小。每个反馈张量可沿一个轴保持长度或增长。`stream.dynamicStateShapes` 显示当前形状。`stateCost.unresolvedSlots` 大于零时，当前可见的空间只代表下限。原生可变缓冲区须在首次调用前确定尺寸。可合并同名状态的固定轴、模型声明的同名维度，并在布局有依据时补齐成对 K/V 的容量。仍无法确定时可用 `stateShapes` 固定槽位。初始零张量始终需要显式授权。
- [按输入绑定原生状态](COREAI-INFERENCE.md#binding-from-public-inputs)要求导出模型的 `input_shapes` 和 `state_shapes` 显式共享维度标签。固定轴可在加载时绑定，动态轴通过 `stream()` 的预填或完整请求形状绑定。每个未决维度都要有来源。`stateInputAxes` 列出所需输入和轴号。解码不能改变同名维度，替换提示成功后才交接会话。不会从提示长度猜缓存容量。
- 推断反馈时分别移除已知的预填和更新输出，剩余动态端口只有完整且唯一的匹配才能接管。整数探测需要完整接口和当前公开输入输出都能支持同一个范围。自动隐藏反馈不能消除词表歧义。此次更新改变了封装程序和模型族的计划版本，旧版显式校准计划需要重新生成。
- 用 `model.programInference` 或 `adaptive-inference inspect Model.aimodel --unit cpu` 检查推断依据与缺口。单文件不读相邻配置。打开受支持的 Core AI 导出目录时，清单、组件角色和所选模型共同决定计划指纹。默认选择主程序，`--component embedding` 可单独加载嵌入组件。当前不自动串联分词、视觉和语言组件。
- [原生会话](STREAMING.md#changing-the-owner-of-a-core-ai-session)支持自动识别唯一匹配的有状态入口。中途迁移要求资产摘要相同、当前逻辑形状和类型一致，且两轮合成往返的公开输出和内部状态逐步吻合。按目标步幅和填充预留副本及下一步更新，保留源状态，等目标调用成功后再切换。BF16 缓存按原始字节复制，仅在数值比较时展开。低于一字节的打包状态、系统内部私有缓冲、Core ML 的 `MLState` 和独立语音适配器的解码状态不参与迁移。
- 只有增长规律经过连续观测和合成比较，才会推算更长前缀的读取成本。与反馈同步变化的公开输入维度可参与匹配，框架不推测实际内容。若增长停在窗口上限或形状偏离规律，限制后续预测区间，保留当前偏好。
- 根据近期实际耗时、预计剩余步数、有效字节、同步和检查成本判断是否迁移。换设备后首步相对稳态多出的时间只计一次。每条序列最多迁出一次、返回一次。`await stream.programStatus` 可查实际偏好、候选、迁移成本和退回原因。无可信功率时仍明确按延迟选路。正确性用例不能证明性能、能耗或真实算子归属。
- ONNX 新增固定尺寸 `[1,C,H,W]` 图像、保持空间大小的卷积和池化、通道归约、带缩放的 Gemm、受限 Einsum、PReLU 和一组激活。图像模型暂不支持降采样、任意动态分辨率和改变输出秩的分类头。具体边界见[模型与算子表](EDITABLE.md#fixed-size-images)。

## 首次加载

普通的 `Adaptive.load(model:goal:)` 先检查模型和本机计划。动态模式没有计划时会读取模型自带的独立样本，校验数值、测量、原子保存，再按目标选择。没有样本时先走基线。可见的前向图按上文规则判断后续请求是否值得切分。应用显式传入 `LocalLearning` 才会在内存里留取成功的基线请求，并在应用安排的后续加载时使用。具体协议见[首次加载和本机学习](API.md#first-use-and-learning)。

普通推理不做全量试跑，固定路线和冻结计划跳过自动校准。新样本、运行目标、功率数据和可用资源都可能改变结论。用 `receipt.planSource` 检查计划从何而来，用 `receipt.decision` 核对当前形状、实际目标和选择依据。

## 不同长度的连续请求

同一个阶段有多个校准类别时，动态模式会记住上一次成功请求的阶段名称和设备偏好。下一次请求仍需按当前类别检查资格和资源。若原来的设备组合上有合格且已驻留的方案，换设备需要在每一轮都比其中最好的方案改善超过 3%。同一设备上允许换算法。发生持续退化或资源不足时仍可改选。

`Decision.switched` 对比同一目标和输入类别上次选择的路线。跨长度的相邻偏好改变需要另行对比。只有成功提交并取得结果的请求更新设备组合。模型输入和可变状态不会随之保存。参见[独立复测方案](../experiments/speech/PLACEMENT.md)。

## 一次请求怎样执行

```text
应用 / CLI  ──→  Adaptive.load(模型, 目标) ──→  ModelHandle
                         │                        │
                   导入器检查模型                 接受输入
                         │                        │
               可见数据流、合法路线     ┌──→  Engine.run
                         │              │         │
                 设备画像、实测计划 ────┘      资源准入
                                                  │
                              选择整条路线，建立本次请求的状态
                                                  │
                         Accelerate / Metal、MPSGraph / Core ML / Core AI
                                                  │
                             等待完成，交付输出与决策记录
                                                  │
                                      反馈给后续同类请求
```

设备自动选择有三个前提。先由模型导入器列出**语义等价**的计算方案，再按输入形状和实机资源判断方案是否能运行，最后用配对的完整请求测量决定是否值得切换。首次运行缺少证据时只走参考路线。`Adaptive.calibrate` 是一次明确的准备操作，不能凭设备型号给一个陌生模型承诺最优解。

| 模型提供的信息 | 框架实际能做的事 | 仍需模型提供方处理的事 |
| --- | --- | --- |
| 单个不透明 `.aimodel` | 按入口、输入形状和实际输出尺寸比较设备偏好。可推断部分反馈关系、词表范围和原生初始尺寸 | 声明不明确的整数取值域或状态关系。改变图内边界需要开放中间激活或等价程序 |
| 单个自带组合声明的 `.aimodel` | 从输出反查生产者，识别分支、合流和残差，校验共享张量的所有读者，比较原入口与分段偏好 | 确认哪些函数共享语义和命名规则。可内嵌独立样本，无须给出执行顺序、设备或路线表 |
| 等价程序包 | 选择静态或动态函数，比较整图与已声明的分段路径 | 说明哪些程序计算相同的结果，给出兼容的张量接口 |
| [ONNX 子集和可编辑 JSON](EDITABLE.md) | 通过统一的 `TensorProgram` 分析依赖和权重，自动生成 CPU、MPSGraph 和 Core ML 候选 | 模型需在支持的算子、形状和内存范围内。完整校准需要配对样本或匹配的计划 |
| 原生可编辑的 `TensorGraph` | 按依赖和形状检查投影、残差、激活和注意力，比较宿主、MPS 和已提供的 Core AI 区域，记录跨区交接 | 为新算子声明可执行语义，提供需要近似改写时的容差与独立参考 |
| 带状态的序列 | 结合提示形状、长度历史和往返成本，在完成的解码步之间迁移满足条件的 KV 和伴随状态 | 未确定容量、持续增长或交错存储的隐藏状态需要独立的迁移契约 |
| [双阶段模型包](ENCODER-DECODER.md) | 选择编码和解码实现，复用前缀或保留只读的交叉注意力 K/V，单独管理解码状态 | 两个可编辑图需显式声明连接语义。当前支持解码栈前的一处交叉注意力 |
| 现有量化语音包 | 识别原生入口和状态，联合选择编码、解码偏好与预填策略，用完成的实际解码工作量校正后续反馈 | 只发布整体解码器时，框架无法逐层重新放置它的内部算子 |

### 迁移与依赖

从旧实现迁移时，使用 SwiftPM 库 `AdaptiveInference` 代替两个历史 Python 包。`Models` 解释模型语义，`Graph` 处理可见依赖和布局，`Runtime` 管理执行与特化，`State` 管理会话，`Scheduling` 处理测量和选择。`Optimization` 提供可组合的量化和专家组件。`Adaptive.swift` 是调用入口。它们只依赖系统框架。Metal 后端的 DeepJIT 分支可单独使用。

旧模型资产保持原位，依照格式和摘要重新核对。不要直接搬用历史路由表。程序文件、系统特化、内存中的函数句柄、校准计划和每会话可变状态各有独立的所有者。两个会话可以共享只读程序，不能共享可写 KV。Python 只在研究和独立校验中用来建造测试资产、核对答案及整理读数。

## 模型和可见边界

| # | 能力 | 实现位置 | 验证和限制 |
| --- | --- | --- | --- |
| 01 | 入口 · 硬件发现 | `Scheduling/Hardware` | `profile` 枚举 CPU 特性、物理内存、Metal 工作集与 ANE。输出不含唯一设备 ID |
| 02 | 组件 · 可用性探测 | `Scheduling/Profiling` | `modelURLAndBindings` 校验复制、Accelerate、MPS、四种 Core AI 偏好的小图，记录准备、首次与预热耗时。不能预测真实模型胜者 |
| 03 | 入口 · 画像与实时资源 | `Hardware`、`Profiling`、`PlanDirectory` | 画像绑定系统、框架、芯片和供电模式。请求时另采样可用页、压力、热状态与负载。可用内存是估值 |
| 04 | 入口 · 资产清单、权重分片、预算 | `Support/Assets`、`Models/Text/Parameters` | 原生验证摘要、成员、路径与张量边界。外部信任锚由应用提供。大语音模型继续引用本地已有资产 |
| 05 | 入口 · 多种导入器 | `Models/Import`、`Models/Speech`、`Models/Text` | 同一入口处理通用程序、等价图包、可见算子图、支持的稠密文本模型和已有 ASR 导出。新的纯权重架构仍需要语义导入器 |
| 06 | 组件 · 依赖、形状、状态、分割 | `Graph/Dataflow`、`Models/Graphs`、`Models/GraphPipeline`、`Models/ProgramTopology` | `graphEdgesCostAndState`、`textGraphOwnership` 检查拓扑、形状、生命周期和状态归属。系统封装图只允许在公开函数间切分 |

## 图执行

| # | 能力 | 实现位置 | 验证和限制 |
| --- | --- | --- | --- |
| 07 | 组件及实验 · BC1S、1×1 投影、QKV 融合 | `Runtime/Projection`、`Graph/TensorGraph`、`experiments/oracles/graphs.py` | `projectionBackends` 与单层独立 FP32 参考。Swift 也可生成 Core ML 卷积图，候选允许 CPU 回退，尚未实测。`Rewrites` 另从可编辑图推导共享输入的投影组合，不能改写系统封装图内部权重 |
| 08 | 组件 · 批量头、逐头、分组、GQA、交叉及因果注意力 | `Graph/Attention` | `attentionAxesAndTiles` 用独立 FP64 参考校验多个 batch、因果偏移、有效长度和四维 key 轴归一化 |
| 09 | 组件及实验 · 查询分块 | `Attention.Strategy`、`experiments/oracles/attention.py` | `inferredRewritesMatchIndependentReference` 与 `pruneScratchBeforeExecution` 验证自动生成的 128 / 256 / 512 分块保留全部 K/V，去掉相同尾块并限制分数缓冲。独立图生成另限制静态展开规模 |
| 10 | 入口 · 静态、动态、多形状、局部失败 | `Models/GraphFamily`、`Runtime/Program` | `familyDispatch` 在同一资产中选静态入口，未见长度走动态参考。缺失函数和错误结果分别排除 |
| 11 | 入口及组件 · 跨层整图与分段 | `GraphPipeline`、`TensorGraph` | `enumerateCutsAndRejectBrokenEdges` 用同一双投影模型验证整图及 CPU / GPU / ANE 偏好组合。计入函数交接和等待。不能假设融合后更快 |
| 12 | 组件 · 布局、步长、补齐和分窗 | `Graph/Layout`、`Graph/WindowLayout` | `denseAndWindowViews` 验证负步长、五维分窗及逆变换。对齐字节数是逻辑估计 |
| 13 | 组件 · 绑定与内存交接 | `Runtime/Bindings` | `modelURLAndBindings` 验证实际可写的 NDArray、Bytes、Metal 和 IOSurface，区分显式重排与宿主暂存。系统内部复制不可见 |
| 14 | 组件 · 有限精度 | `Runtime/Projection` | `finiteRewrites` 校验 RMSNorm、SiLU、半精度缩放残差和溢出拒绝。低精度图仍需逐个比较 |
| 15 | 组件 · 表达式与交叉注意力复用 | `TensorGraph`、`Graph/CrossAttention` | `pureComputationIsLocal`、`requestScopedCrossAttention`。纯表达式按后端隔离。静态 K/V 按一次请求的输入与权重建立，新输入必须换对象 |

## 编译、特化和故障

| # | 能力 | 实现位置 | 验证和限制 |
| --- | --- | --- | --- |
| 16 | 组件 · 图身份与不可变权重 | `Runtime/Artifact` | `recipeIdentityAndRepairPolicy` 覆盖图内容、依赖、权重字节、布局、形状、精度、入口、状态、重写和附加签名。应用构建器负责声明依赖 |
| 17 | 组件 · 资产复用 | `ArtifactStore`、`PreparationPool` | `artifactPublicationAndSpecialization`、`preparationDeduplicatesAndUnpins`。文件锁、临时发布、摘要复核、并发去重。文件复用与系统特化命中分开记录 |
| 18 | 入口及组件 · 预特化、打开、执行与状态 | `Runtime/ProgramStore`、`Runtime/Program` | `specialize` 不解析函数，`prime` 按名打开。`sharedNativeHandle` 校验共享和偏好隔离。系统决定特化驻留时长 |
| 19 | 组件 · ANE 重载恢复 | `ProgramStore.recover` | `recoveryTransaction` 注入全入口查找错误，真实子进程预热、定向失效和输出校验。默认关闭，仅对命中后且全入口匹配的失败重试一次。正在使用的特化可能无法删除 |
| 20 | 实验及组件 · 隔离和失败留痕 | `IsolatedProbe`、`experiments/validate_variants.py` | `workerOutcomes` 区分超时、信号和非零退出。每个高风险实例独立进程。保护性终止不能归因于 SDK 崩溃 |

## KV 与会话

| # | 能力 | 实现位置 | 验证和限制 |
| --- | --- | --- | --- |
| 21 | 组件及实验 · 因果预填、解码和重算 | `State/SequenceSession`、`Models/Text` | `isolatedVariant` 在完整重算、显式和原生 KV 上交错两个会话，比较完整历史、每步输出、重置和替换提示 |
| 22 | 组件及实验 · 三种 KV 布局和槽更新 | `State/PortableKV`、`experiments/oracles/graphs.py` | 合并、分通道、逐头，比较有效区和未写尾部。注意力读取旧前缀并单独加入当前一次。已知不安全的同次写后读取图不注册 |
| 23 | 实验及组件 · 切片、门控和单查询归约 | `PortableKV`、`experiments/oracles/state_compat.py` | 动态切片更新仅在 GPU 偏好隔离验证，ANE 路径使用门控。构图兼容层仅在实验中。未默认引入页间移位、前后缀分割 |
| 24 | 组件 · 分页、分组查询、在线 softmax | `State/PagedKV`、`SoftmaxPartial` | `pageBoundariesAndLatePreparation` 等检查跨页、分块归并、多 token 和全局偏移。分页正确性不意味着必然加速 |
| 25 | 组件 · 预算与写入失败 | `MemoryBudget`、`ProgramState` | `budgetAndStateIsolation`、`noReplayAfterSubmission`。共享预算只覆盖被管理的缓冲。失败的可变状态须重新建立 |
| 26 | 组件 · 预编译和淘汰 | `Runtime/Preparation`、`Lookahead` | 有界队列、并发限制、使用中保护、缓存去重和准备提前量。未就绪时可走已知可用的通用路径 |
| 27 | 组件 · 容量切图 | `State/ProgramPages` | `realCapacityHandoff` 验证 3→4→5 图切换、NDArray 页地址及全局位置，使用实机程序和同一独立参考 |
| 28 | 入口 · 原生状态布局 | `Program.makeState`、`SpeechRunner` | 按函数描述符创建状态。`interleavedSpeechRequests` 对照独立请求。没有迁移契约的解码器保持固定 |
| 29 | 组件 · 显式迁移、并行计算与归并 | `PortableKV`、`SplitProjection` | `crossesDevicesWithoutDroppingHistory`、`projectionBackends` 使用 Metal 私有缓冲和真实 CPU / GPU 工作。不能从该结果推断可迁移 Core AI 私有状态 |

## 调度和验证

| # | 能力 | 实现位置 | 验证和限制 |
| --- | --- | --- | --- |
| 30 | 入口 · 设备选择与强制指定 | `Adaptive`、`Models/Import` | CPU、MPS、Core AI 系统默认、仅 CPU 和两种加速器偏好。同一模型句柄可逐请求选择目标，显式选择失败直接报告 |
| 31 | 入口 · 延迟、芯片能耗和 EDP | `Scheduling/Calibration`、`Scheduler` | `pairedObjectivesAndSafety` 检查配对轮次、跨轮中位数、噪声、数值失败和功率缺失。`LatencyFallbackTests` 覆盖功率缺失、读取中断和目标切换。`measuredGoal` 表示实际使用的测量目标。缺可比功率时使用延迟，缺可用计时时只运行基线。两者都不宣称按能耗校准 |
| 32 | 组件 · 预计步骤和完整请求 | `RequestMeasurement.estimate`、`TextWorkload` | 预填成本加预计步数乘单步成本只作候选估算。计划使用完整请求。语音长度由可见输入确定，不读取未来 token |
| 33 | 入口 · 计划持久化和失效 | `PlanDirectory`、`Calibration.matched` | `coldAndWarmAndPlanReload`、`independentShapeQualification` 检查硬件、堆栈、模型、供电、形状和输入次序。独立复测重读计划并核验 SHA |
| 34 | 入口 · 资源准入与退避 | `Engine.run` | 只重试提交前拒绝。`SpeechLab replay` 在真实转写前注入一次准入拒绝，检查替代、退避、恢复和强制指定失败 |
| 35 | 入口 · 在线反馈 | `Scheduler.observe` | `feedbackSwitchesRollsBackAndNeverGuessesJoules`、`feedbackCanRecoverAfterBothDevicesChangeSpeed` 和 `interruptedEnergyFeedbackDoesNotPinATrial` 验证持续退化、试用、最短驻留、设备恢复和读数中断。正常语音测试未接入在线能量计，能耗决策使用校准表。`ChipPowerLog` 和 `Scheduler.observeSharedPower` 在同类请求的连续窗口上检查用时与芯片能耗是否同时恶化。专用能量计保留原语义 |
| 36 | 组件 · 冷热成本和跨阶段选择 | `Graph/Dataflow`、`Series`、`GraphPipeline` | 估算包含准备、传输、同步、峰值和复用次数。自动模式按有测量的完整路线决策。没有公开中间张量时保留整图 |
| 37 | 入口 · 量化语音模型 | `Models/Speech`、`Models/Tokenizer` | 只读映射 I8 嵌入、原生音频特征、分块预填、状态解码和字节级输出。校准分别检查有效编码向量与完整 token，旧版计划隔离 |
| 38 | 实验 · 对照和审计 | `experiments/Measurement`、`experiments/speech` | 五组、轮换、独占锁、原始 JSONL、CSV、离线 HTML 和独立重算。主实验的完整默认路径受资源保护限制 |
| 39 | 入口及组件 · 迁移 | `Workload`、`Calibrator`、`experiments/check_cli.py` | 非语言图、双层语言模型、语音共用调度器。分别验证首用、加载、选择、回退和独立输入 |
| 40 | 组件 · 低比特、专家和分块 | `Optimization/Quantization`、`Optimization/Experts` | `lowBitLinear`、`expertDispatchAndPrefetch` 验证 Metal 内 I4/I8 解包与归约、专家热度预取和异构归并。没有完整 MoE 模型加速证据 |

## 如何解释

实验资产的生成、实机探测、自动资格登记和生产请求是四个独立步骤。可编辑计算图能显式构造投影和注意力候选。封装的语音资产只暴露两个模型之间、解码器各函数之间的边界。语音测量无法证明全部 40 项组件对该模型都有收益。详见[结果和适用范围](RESULTS.zh.md)、[接口说明](API.md)和[实验复现](../experiments/README.md)。
