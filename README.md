# solo-0203-tensor-frontier

有内存界的标号张量网络执行计划。连接多输入张量的命名下标，搜索前沿路径并用独立求和复核实测逻辑驻留峰值。

## 运行

在项目根目录使用 Python 3.11.2。只依赖标准库，无需安装步骤。

```sh
python3 -m compileall -q tensorfrontier
python3 -m tensorfrontier.demo compile
```

## 调用示例

```python
from tensorfrontier import Tensor, bind, compile, run

left = Tensor(('row', 'k'), (2, 2), (1, 2, 3, 4))
right = Tensor(('k',), (2,), (5, 6))
network = compile((left, right), ('row',))
result = run(network, bind(network, 2))
assert result.tensor.values == (17.0, 39.0)
assert result.temporary_peak == 2
```

## 输入和运行边界

输入为 1 至 8 个具有唯一轴名的稠密张量。同名轴跨操作数共享维度，输出指定保留轴及顺序。优化在二叉子集计划中追踪算术工作量和逻辑临时元素槽位两个维度。输入槽单独记录；临时峰值包含新分配的输出且区分透传。槽数是逻辑模型，Python 堆、CUDA 或设备峰值不在该指标内。

## 工作流验证

| 命令 | 预期行为 |
| --- | --- |
| `python3 -m tensorfrontier.demo compile` | 共享轴按正确的子集归属界定何时可消去 |
| `python3 -m tensorfrontier.demo plan` | 搜索驻留峰值与算术工作量的非支配计划 |
| `python3 -m tensorfrontier.demo execute` | 二叉树结果与直接求值一致且临时容量不越界 |
| `python3 -m tensorfrontier.demo output` | 结果按指定轴排列并支持全量求和得标量 |
| `python3 -m tensorfrontier.demo replay` | 相同几何可换数据后重用计划 |
| `python3 -m tensorfrontier.demo audit` | 独立收缩检查值且日志回放检查逻辑峰值 |
| `python3 -m tensorfrontier.demo lifetime` | 末尾仅有输出缓存且峰值从日志重建 |
| `python3 -m tensorfrontier.demo hyperedge` | 某共享轴仍在未读入的操作数时保留其变元 |
| `python3 -m tensorfrontier.demo axis_validation` | 同名轴尺寸统一且输出轴存在 |
| `python3 -m tensorfrontier.demo pass_through` | 透传复用外部输入而转置按实际槽数计费 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 两阶段批推理（特征投影 + 得分）

在既有 `compile` / `bind` / `run` 入口之上，`tensorfrontier` 提供按工单驱动的两阶段批推理。工单是一份自描述 JSON，公开精确输入、样本标识、输出轴、允许的设备布置与计划、各交接端存储格式（`f8` binary64、`f4` binary16，half-even 舍入）、临时字节额度与逐坐标容差，以及两种合法划批方式。

```sh
python3 -I tools/make_work_order.py
python3 -I tools/acceptance.py
```

调用方在执行前即可取得额度内的合法计划；执行后收据按执行端给出可独立回放的临时驻留字节峰值（同端交接两端缓冲并存均计入，原始输入另列），并以工单原始精确输入的集中有理收缩为共同参考，给出两阶段实际保存/读回值与覆盖实际误差的逐坐标绝对误差区间，定位最早超差阶段。

```python
from tensorfrontier import (
    certify_two_stage,
    legal_plans,
    load_two_stage_order,
    run_two_stage,
)

order = load_two_stage_order("work_orders/two_stage_order.json")
budgets = order.raw["byte_budgets"]
for projection in legal_plans(order, budgets):
    print(projection.placement_id, projection.within_budget)
placement = order.placement("P2-split-f8-highpeak")
receipts, ledger = run_two_stage(order, placement, budgets, order.batching[0])
verdict = certify_two_stage(order, placement.placement_id, receipts, budgets)
print(verdict.status)  # deliverable | over_quota | over_tolerance | undecided
```

裁决规则（核验方只计停止信号时已收到的有效回执，迟到回执不改变同一停止信号的结论）：

- 全部布置证实超额：`capacity_insufficient`（容量不足）；
- 已有布置证实在额度内，且其余未证实超额的布置全部证实超差：`precision_insufficient`（精度不足）；
- 其余：`certification_pending`（认证未定）并列出未定布置。

验收覆盖反转场景：逻辑槽位更少的候选因同端交接缓冲并存而超额，槽位更多但拆分到不同执行端的候选可以交付；同一批固定样本在两种划批方式与乱序回执下，投影与得分均按原样本标识和指定输出轴齐全交付，不漏交、不串位、不重复。

