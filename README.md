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
| `python3 -m tensorfrontier.demo exact_counts` | 沿绑定计划交付精确整数计数，正坐标带逐因子见证、零坐标无见证 |
| `python3 -m tensorfrontier.demo indistinguishable_float` | 两个相差一的超大计数普通浮点读数无法区分，整数与见证仍逐项准确 |
| `python3 -m tensorfrontier.demo shards` | 完整与分片两种布局、不同到达顺序下计数一致，回执分类旧版/缺片/冲突/重复 |
| `python3 -m tensorfrontier.demo witness_review` | 同版因子可重验见证，跨请求/版本/坐标或伪造令牌一律拒绝 |
| `python3 -m tensorfrontier.demo byte_budget` | 按峰值驻留字节给出容量，覆盖计数、见证核验与交付并可回放 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 具名布尔因子的精确整数推断

浮点收缩只给出近似值；两个相差一的大计数在普通浮点读数下可能完全相同。布尔因子用具名轴上的允许组合登记表，推断沿每个请求已经绑定的二叉计划执行，但载荷换成精确非负整数计数。

```python
from tensorfrontier import Factor, submit, review

factors = (
    Factor("F", ("a", "b"), (2, 2), ((0, 0), (0, 1), (1, 1))),
    Factor("G", ("b", "c"), (2, 2), ((0, 0), (1, 1))),
)
# 临时数值槽仍走原绑定计划的预算；字节预算覆盖计数、见证核验与交付
delivery, _, _ = submit("request-1", "v1", factors, ("a", "c"),
                        slot_budget=8, byte_budget=10 ** 9)
delivery.counts            # 精确 int 元组，零坐标计数为 0
witness = delivery.witnesses[0]
assert witness is None or review(witness, factors, "request-1", "v1",
                                 ("a", "c"), (0, 0))
delivery.factor_versions   # 每个因子的版本回执
delivery.coverage          # 每个因子的坐标容量与允许组合数
```

因子版本可拆成多端分片。`Assembler` 对较旧版、同版缺片、同版冲突分别给出回执，共用同版分片的重复重送只计一次；`assemble_and_submit` 在两种完整分片布局和任意到达顺序下交付与参考器逐项一致的计数。见证令牌绑定请求、版本和坐标，复核方只能用同版因子在同一请求和坐标上重验，移用即失败。

