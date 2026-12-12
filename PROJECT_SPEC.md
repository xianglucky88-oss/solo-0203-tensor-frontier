# 有内存界的标号张量网络执行计划

使用者是需要研究小型命名轴张量图的计划、约束和执行账本的算子运行时开发者。

输入为 1 至 8 个具有唯一轴名的稠密张量。同名轴跨操作数共享维度，输出指定保留轴及顺序。优化在二叉子集计划中追踪算术工作量和逻辑临时元素槽位两个维度。输入槽单独记录；临时峰值包含新分配的输出且区分透传。槽数是逻辑模型，Python 堆、CUDA 或设备峰值不在该指标内。

## 核心实体

稠密操作数、命名轴、轴关联集合、子网、收缩节点、Pareto 前沿、可执行计划、临时驻留记录、输出张量。

## 工作流合同

| 入口 | 正常行为 | 边界或失败 |
| --- | --- | --- |
| `tensorfrontier.network:compile` | 共享轴按正确的子集归属界定何时可消去 | 不合法的输出轴或尺寸冲突拒绝 |
| `tensorfrontier.planner:optimize` | 搜索驻留峰值与算术工作量的非支配计划 | 预算不足返回可达的最低峰值 |
| `tensorfrontier.execute:run` | 二叉树结果与直接求值一致且临时容量不越界 | 不合法计划或分配导致拒绝 |
| `tensorfrontier.evaluate:sum_product` | 结果按指定轴排列并支持全量求和得标量 | 轴序错误会改变坐标与值的对应关系 |
| `tensorfrontier.runtime:bind` | 相同几何可换数据后重用计划 | 伪造计划成本被执行器拒绝 |
| `tensorfrontier.audit:verify` | 独立收缩检查值且日志回放检查逻辑峰值 | 值或资源记录任一不一致即核验失败 |
| `tensorfrontier.ledger:replay` | 末尾仅有输出缓存且峰值从日志重建 | 损坏的驻留总数被拒绝 |
| `tensorfrontier.incidents:incidence` | 某共享轴仍在未读入的操作数时保留其变元 | 提前求和会丢失共同乘积 |
| `tensorfrontier.network:compile` | 同名轴尺寸统一且输出轴存在 | 尺寸冲突和未知轴立即拒绝 |
| `tensorfrontier.unary:plan` | 透传复用外部输入而转置按实际槽数计费 | 转置预算不足不能分配输出 |

## 模块职责

| 源文件 | 职责 | 入口或实体 |
| --- | --- | --- |
| `tensorfrontier/__init__.py` | Labeled dense tensor networks with exact binary-plan frontier search. | `Tensor`, `compile`, `bind`, `run`, `sum_product` |
| `tensorfrontier/audit.py` | Check both numeric output and resource claims against independent accounts. | `verify` |
| `tensorfrontier/binding.py` | Identify network structure independently of its numerical payload. | `signature` |
| `tensorfrontier/boundary.py` | Keep internal labels until all incident operands have been consumed. | `axes_for` |
| `tensorfrontier/candidate.py` | Represent the immutable execution tree and summarized costs. | `Plan` |
| `tensorfrontier/coordinates.py` | Enumerate the Cartesian product for a declared axis order. | `indices` |
| `tensorfrontier/cost.py` | Instantiate a binary candidate and its argument-order-dependent metric. | `contract` |
| `tensorfrontier/demo.py` | Validate a multiway hyperedge, budget accounting and checked plan reuse. | `example`, `main` |
| `tensorfrontier/dimensions.py` | Unify shapes into a canonical global label-to-dimension table. | `collect` |
| `tensorfrontier/evaluate.py` | Construct a result through the public network-to-execution path. | `sum_product` |
| `tensorfrontier/execute.py` | Run the postorder schedule and retain only live temporary values. | `run` |
| `tensorfrontier/frontier.py` | Discard dominated subplans whose held result has the same label scope. | `nondominated` |
| `tensorfrontier/incidents.py` | Index the incident operand subset of every tensor label. | `incidence` |
| `tensorfrontier/kernel.py` | Materialize a binary or unary contraction in its requested output order. | `contract` |
| `tensorfrontier/ledger.py` | Recompute resource peak and detect malformed allocation logs. | `replay` |
| `tensorfrontier/masks.py` | Enumerate disjoint, unordered nonempty binary cuts of a subset. | `partitions` |
| `tensorfrontier/metering.py` | Track live temporary buffers separately from externally owned input slots. | `Meter` |
| `tensorfrontier/metric.py` | Measure contraction work and peak slots for a specific serial child order. | `joined` |
| `tensorfrontier/network.py` | Compile operand geometry into an immutable labeled tensor network. | `Network`, `compile` |
| `tensorfrontier/offset.py` | Translate a global coordinate map to an operand's row-major position. | `position` |
| `tensorfrontier/output.py` | Validate the user-specified observable order of output labels. | `validate` |
| `tensorfrontier/planner.py` | Search an exact Pareto frontier over binary contraction trees. | `optimize` |
| `tensorfrontier/reference.py` | Contract all labels at once as an independent numeric oracle. | `evaluate` |
| `tensorfrontier/reorder.py` | Permute an already materialized tensor without changing coordinate values. | `permute` |
| `tensorfrontier/report.py` | Publish the tensor and resource ledger as separate immutable values. | `Result` |
| `tensorfrontier/runtime.py` | Carry a validated plan with a stable external shape binding. | `Executable`, `bind`, `validate` |
| `tensorfrontier/schedule.py` | Flatten the ordered tree to an auditable postorder operation sequence. | `operations` |
| `tensorfrontier/select.py` | Select the cheapest feasible plan under a caller's slot budget. | `CapacityError`, `choose` |
| `tensorfrontier/strides.py` | Build row-major strides from trailing dimension products. | `row_major` |
| `tensorfrontier/tensor.py` | Store one immutable dense labeled operand and its physical indexing geometry. | `Tensor` |
| `tensorfrontier/unary.py` | Account for reducing or permuting a single input. | `plan` |
| `tensorfrontier/validate.py` | Recompute structural and numeric plan invariants before execution. | `require` |
| `tensorfrontier/volume.py` | Calculate scalar slot volume including scalar intermediates. | `slots` |
| `tensorfrontier/duet/workorder.py` | Bind a two-party split: segments, per-endpoint input-version hashes, result axes, element caps. | `WorkOrder`, `build_order`, `slice_operand` |
| `tensorfrontier/duet/budget.py` | Meter logical elements held beyond an endpoint's original inputs, including coexisting intermediates and the outbox. | `BudgetMeter`, `BudgetViolation` |
| `tensorfrontier/duet/endpoint.py` | Run one endpoint on its slice only; fsum chunks and bisect when an exact partial leaves the finite range. | `run_endpoint`, `EndpointRun` |
| `tensorfrontier/duet/receipt.py` | Sealed, self-contained, JSON-exact receipts binding order/sample/segment/versions/axes/peak. | `Receipt` |
| `tensorfrontier/duet/merger.py` | Reconstruct the full result from receipts without tensors; exact-cover, dedupe, conflict and version checks. | `merge`, `MergeFailure`, `MergeReport` |
| `tensorfrontier/duet/summing.py` | Exact summation that stays finite when an intermediate overflows but the total is representable. | `cancellable_fsum` |
| `tensorfrontier/duet/inbox.py` | Offline JSON inbox allowing out-of-order and duplicate delivery. | `Inbox` |

## 两端分段协作合同

| 入口 | 正常行为 | 边界或失败 |
| --- | --- | --- |
| `duet.workorder:build_order` | 切分轴被分成两个非空、互不重叠、联合穷尽的区段，并按各端实际持有的切片/共享载荷计算版本哈希 | 切分点越界、分裂轴不在任何操作数中、输出包含分裂轴时拒绝 |
| `duet.endpoint:run_endpoint` | 仅依据本端切片与允许的共享输入产出覆盖本端区段的有限回执，峰值不超工单上限 | 输入版本不符拒绝；精确部分和超域时自适应二分，宽为 1 仍超域报错；超额抛 `BudgetViolation` |
| `duet.receipt:Receipt.from_json` | 校验封条并以 `float.hex` 精确还原有限载荷 | 封条不符或载荷非有限立即拒绝 |
| `duet.merger:merge` | 精确覆盖、版本与预算全部通过后，按指定轴序逐元素精确求和 | 缺件/重叠、同覆盖异值、不相容版本、预算谎报、绑定不符分别报错，绝不把空位当零 |

## 验证边界

本项目按 README 的本地命令验证输入、核心计算以及有限参考样例。完整测试套件延后建设。
