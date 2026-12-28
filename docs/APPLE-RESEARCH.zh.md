# 从 Apple 研究看 Adaptive 的图分析与异构调度

最值得优先解决的问题是**怎样在运行前排除明显吃亏的切分，同时保留值得实测的方案**。计算密集的区域可能适合加速器，但把它单独移过去，可能增加布局转换、同步和状态迁移。最终应比较用户完成同一请求的总成本。

## 现有边界

按 Swift 实现 `4305541` 和[公开接口](API.md)，Adaptive 已能分析可见数据流、检查切分和状态约束、校准完整路线并根据反馈调整选择。模型自带样本优先，缺少计划和样本时走基线，应用可主动开启本机学习。详见[能力与验收边界](CAPABILITIES.zh.md)。

Core AI 只暴露完整函数时，调度粒度止于函数。模型声明了可组合的子函数，或导入器能看见算子及其依赖时，才有更细的切分空间。GPU、ANE 偏好无法证明实际算子归属。下文的优先级是设计建议，文献中的结果来自各自的模型和硬件，本文没有新增 Adaptive 实测。

## P0 · 先把切分的代价算清楚

**按设备和阶段估计区域耗时。** [MobileOne](https://machinelearning.apple.com/research/mobileone) 发现参数量和浮点运算量很难直接预测移动端延迟。[MLX 在 M5 上的分析](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) 展示了首词计算和后续生成受不同瓶颈制约的情况。文中的 GPU 神经加速器与 ANE 是不同硬件。

建议按芯片、系统和运行时、区域结构、形状、精度、布局、执行阶段和驻留情况匹配样本。缺样本时，可用计算量除以有效算力、读写量除以有效带宽，两者取较大值作为理想重叠时的粗估，再计入启动、必要转换和等待。只用粗估筛选候选，明确记录未知项。已有整段计时覆盖的开销不重复累加。

**沿依赖边计算切分成本。** [UPSCALE](https://machinelearning.apple.com/research/unconstrained-channel-pruning) 发现分支网络剪枝引入的复制足以抵消计算节省。[ANSA](https://machinelearning.apple.com/research/on-device-scene-analysis) 展示了多个任务在共享主干不同深度取用特征的做法。

例如主干输出同一个张量给两个分支，再合并结果。比较整图执行、分支一起迁移、只迁移一支三种方案。只有两支确实共享目标缓冲区和布局时，转换才计一次。旧缓冲区保留到最后一次读取，峰值内存需含同时存活的副本。只有执行器能证明并行时才按关键路径估时，并计入汇合等待。统一内存下也应区分逻辑张量大小和实际复制量。

**给出能复核的选择理由。** [Talaria](https://machinelearning.apple.com/research/talaria) 把编译后的性能信息对应到计算图，并支持比较改写方案。建议在 Swift 决策记录中列出切分点、淘汰原因、估计来源、与基线的差值和独立复测结果。Apple 内部工具的分析能力不能推定为公开 SDK 能力。延续现有能耗规则，缺少可比较的功率样本时明确回退到实测延迟，连计时也没有时使用基线。不能把估计字节或毫秒换算成实测毫焦。

## P1 · 扩展合法候选，按完整请求选优

| Apple 的观察 | 建议与限制 |
| --- | --- |
| [ANE Transformer 部署](https://machinelearning.apple.com/research/neural-engine-transformers) 在 Core ML 中探索通道优先四维布局、1×1 卷积、分头注意力及末轴对齐。 | 对可见图生成等价候选，包含前后布局转换一起比较。检查权重映射、掩码和 softmax 的 key 轴。旧平台对齐规则不能硬编码给新设备。 |
| [Core ML 上的 Llama](https://machinelearning.apple.com/research/core-ml-on-device-llama) 用有状态 KV 降低逐步传入和传出缓存的开销。 | 分开记录建态、预填、每步更新和结束成本。用预期步数初筛，再以完整会话复核。状态绑定会话，缺少兼容迁移协议就固定路线。 |
| [FastVLM](https://machinelearning.apple.com/research/fast-vision-language-models) 提高图像分辨率会增加编码开销，也会让下游处理更多视觉词元。 | 沿图传播输出形状到后续阶段，比较首个结果和整个请求的延迟。不能为提速自动降低输入质量。这也适用于音频帧或其他可变长度输入。 |
| [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) 研究闪存读取量、连续性与跨步复用。[SpecMD](https://machinelearning.apple.com/research/specmd-expert-prefetching) 讨论专家访问规律及预取。 | 分开估算冷加载和已驻留成本。预取需考虑命中概率、内存压力和错误驱逐代价。稀疏模型中的复用规律需要在目标工作负载上重新确认。 |

## P2 · 需要模型作者配合的方向

[FastViT](https://machinelearning.apple.com/research/fastvit) 的结构重参数化、[BatchQuant](https://machinelearning.apple.com/research/batchquant) 的混合精度搜索、[Parallel Track](https://machinelearning.apple.com/research/parallel-track) 的跨设备同步优化都涉及训练或架构设计。适合接收作者提供的可替换版本，经相同输入和独立样本检验后再加入候选。不能据此删除任意残差、改变权重精度或跳过必要同步。

Apple 基础模型的[逐算子精度选择](https://machinelearning.apple.com/research/introducing-apple-foundation-models)、[跨层 KV 共享](https://machinelearning.apple.com/research/apple-foundation-models-2025-updates)与[按提示选择专家](https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models)也提示了模型包值得声明的信息。导入器可以读取允许的精度版本、共享状态的读写关系和专家驻留周期。仅凭形状相同，无法判断两层能否共享可写缓存。

## 优化分支上的第一步

以下是 `codex/graph-partitioning` 的代码草案，尚未编译和实测。它没有内置任何论文里的速度、功率或设备胜负规则。

| 研究启发 | 本轮代码和适用范围 |
| --- | --- |
| ANSA、UPSCALE | [图分析](../Sources/AdaptiveInference/Graph/Analysis.swift)按依赖排序，追踪共享输入、最后一次读取、动态形状和逻辑存活量。[切分器](../Sources/AdaptiveInference/Graph/Partitioning.swift)先把共用状态及不可转移值的读者放在同一设备，再用有限预算尝试多处分割。 |
| MobileOne、LLM in a Flash | [路线估算](../Sources/AdaptiveInference/Graph/Dataflow.swift)区分常驻与冷加载，也区分计算、传递与临时内存。调用端提供分段耗时和方向相关的传递开销，缺少可用传递路径的候选被排除。此处没有实现闪存分页。 |
| MobileOne、Talaria | [计时筛选](../Sources/AdaptiveInference/Graph/TimingScreen.swift)只在未接功率计的校准中处理普通混合投影。以开发样本上各阶段的耗时中位数初选，实测范围可能重叠时保留复测机会。已计入 MPS 调用的打包、等待和回读不再收费。是否启用仍取决于完整请求的数值检查及多轮结果。 |
| 可观察的切分理由 | [可编辑模型](EDITABLE.md)通过 `inspect` 展示依赖、读者、逻辑存活量和不同路线的跨界字节。ONNX 子集和 JSON 共用 [TensorProgram](../Sources/AdaptiveInference/Graph/TensorProgram.swift)，支持二维及 ONNX 的单批次三维 Float32 接口。 |
| ANE Transformer | [生成器](../Sources/AdaptiveInference/Runtime/ANEGraph.swift)将可见投影转为通道优先的 1×1 卷积，比较同源投影融合、按头处理及保留完整 K/V 的查询分块。生成的是 Core ML 模型，允许系统回退 CPU。仅对支持的无状态片段生成候选，未经实机验证。 |
| 共享分支和设备边界 | 对提供组合声明的 Core AI 模型，[程序拓扑](../Sources/AdaptiveInference/Models/ProgramTopology.swift)尝试把有直接依赖关系的中间函数一起切换偏好。搜索时只知道命名值，无法由此判断真实传输量。 |

例如，某张量既有残差读者，又被两个分支使用。同一张量出现在同一消费者的两个参数时只计一条传递边。若两个不同消费者都跨设备取值，通用估算按两次算，直到执行器明确提供复用依据。可组合 Core AI 函数的初筛只统计跨界的不同张量名，用来决定先考察哪些组合。两种数字都不能当成硬件传输次数。

## 框架怎样判断是否值得切分

[分段成本模型](../Sources/AdaptiveInference/Graph/Partitioning.swift)先找出当前形状和内存限制下代价最低的整图方案。以延迟为例，整图耗时减去切分后的计算时间和摊销加载时间，剩余部分就是能承受的传递与同步成本。这个值如果小于零，即使搬运免费也不划算。能耗目标同理。不能把传递字节数直接换成毫焦。

[实测决策](../Sources/AdaptiveInference/Scheduling/GraphDecision.swift)按同轮完整请求比较整图、同一偏好的多入口和混合偏好方案。举一个假设的例子，默认入口耗时 10 毫秒，另一条整图路线 8 毫秒，切分后 7.95 毫秒。相对默认入口节省 20.5%，相对可用整图只节省 0.625%。这时框架会保留 8 毫秒的整图。实际判定还会检查多轮波动、供电、加载和可用性。没有可信能耗对照时明确使用延迟。例子只说明规则，当前代码未运行验证。

## 如何判断方向有效

后续评估应同时保留直接调用系统、最佳合格固定路线和动态调度。先看小图上筛选是否错过最优解，再看未参与校准的请求上动态选择比固定路线慢多少、切换花了多少、峰值内存是否超预算。分别覆盖分支汇合、可变形状和跨步状态。只有正确性通过且整条路线有稳定收益，才扩大自动启用范围。
