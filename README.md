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

## 两端分段协作（duet）

`tensorfrontier.duet` 在单端收缩之上实现两端离线分段交付，归并方不持有任何原张量。

- 工单 `duet.build_order` 绑定工单 id、样本、被消去的分裂轴、各端互不重叠且联合穷尽的区段、各操作数切片与共享输入的内容版本哈希、结果轴序，以及各端“原输入之外同时持有的逻辑元素”上限。
- 端侧 `duet.run_endpoint` 只接收本端切片和工单允许的共享输入；块内用 `math.fsum` 精确累加，块的精确部分和一旦离开有限浮点范围就自适应二分成更细的有限回执。所有原输入之外的中间量（含新旧并存的累积器、工作区、已生成待发送回执）都经 `BudgetMeter` 计量，峰值写入每份回执，超上限直接拒绝。
- 回执 `duet.Receipt` 自包含并加密封，绑定工单、样本、区段、输入版本、结果轴/形、有限载荷与峰值；JSON 经 `float.hex` 精确往返，篡改封条会被拒绝。
- 归并 `duet.merge` 只看工单和回执：校验封条/绑定/版本/预算，检查无缺口、无重叠、不出界的精确覆盖，重复交件只计一次，同覆盖异值和不相容版本分别报错，任何空位绝不补零；通过后逐元素用抵消安全精确求和还原指定轴序的批结果。

```sh
python3 -I -m tests_duet.acceptance
# 或注册为项目工作流：
python3 -m tensorfrontier.duet.demo
```

验收在同一批样本上采用两种合法分区和不同回包顺序，与集中完整收缩比较：正常非零读数相对误差 ≤ 1e-9；次正规允许一个最小浮点间距且必须判对可表示的非零符号；真实零单列。覆盖正负分段抵消、单项乘积均可表示但某端精确部分和超域而合并后可表示的样本，以及缺件、版本冲突、同覆盖异值和额度违规不得标记成功。
