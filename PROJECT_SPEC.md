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
| `tensorfrontier.corrections:process_order` | 凭上一版交接档案与 delta-only 回执按原样本/输出轴交付新值及有符号变化；重送去重、跨站同坐标求和、冲突/待定分列、档案与驻留双上限分别举证 | 越权坐标、同身份异载荷冲突、待定版次、档案字节超限、验收进程驻留超限、来源摘要不符均按类别拒绝或单列，不得报成真实无变化 |
| `tensorfrontier.correction_worker:run_acceptance_worker` | 隔离子进程用独立参考 oracle 重算集中结果并实测峰值驻留字节，按正常非零相对误差 1e-9、次正规一个最小间距核对 |  worker 失败或数值不一致即验收失败 |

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
| `tensorfrontier/corrections.py` | Delta-only additive correction delivery: work orders, handover archive, byte-counted archive receiver, receipt ledger, allowlist, coordinate aggregation, signed changes, limit evidence and two-distribution batch convergence. | `WorkOrder`, `CorrectionReceipt`, `HandoverArchive`, `process_order`, `process_batch`, `encode_archive`, `numeric_close` |
| `tensorfrontier/correction_worker.py` | Isolated acceptance worker that recomputes the centralized corrected result with the one-shot reference oracle and meters peak resident bytes; parent-side subprocess launcher. | `accept_job`, `run_acceptance_worker`, `resident_peak_bytes` |
| `tensorfrontier/correction_scenario.py` | Canonical independently checkable scenarios: mandatory single-input work order, nonlinear two-input joint-vs-separate case, both receipt distributions and every report category; writes `deliveries/`. | `run_demo`, `mandatory_network`, `nonlinear_network` |
| `tensorfrontier/correction_cli.py` | `python -m tensorfrontier.correction_cli` command-line entry for the correction workflow. | `main` |
| `tensorfrontier/correction.py` / `tensorfrontier/redelivery.py` | Compatibility re-export aliases for `tensorfrontier.corrections`. | re-exports |

## 验证边界

本项目按 README 的本地命令验证输入、核心计算以及有限参考样例。`tests/test_corrections.py` 以标准库 `unittest` 覆盖加性更正交付的全部合同（必交付单输入工单、两输入联合与单独变化交叉项、两种回执分配收敛、字节/驻留超限举证、重送去重、跨站求和、同版冲突、待定版次、舍入相同的微小变化与次正规容差、CLI 端到端），可用 `python3 -m unittest discover -s tests -v` 运行。完整测试套件其余部分延后建设。
