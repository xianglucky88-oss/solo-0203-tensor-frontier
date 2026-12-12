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
| `python3 -m tensorfrontier.demo segmented` | 两端分段交付按指定轴顺序重建整批 |
| `python3 -m tensorfrontier.demo receipts` | 相同回执只计一次、缺件指出未覆盖区段 |
| `python3 -m tensorfrontier.accept` | 必交付工单在两种分区与两种到达顺序下全数通过 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。

## 两端分段交付

工单把每个样本待消去的轴划成互不重叠的区段。`box` 布局把消去域切成索引子盒，每端收缩自己的盒子并上交**精确部分和**；`split` 布局让每端独占一组输入并收缩其自身的消去轴。接收方只凭工单和两端回执即可重建整批。

- 回执绑定工单摘要、样本、区段、实际读取的输入版本与输出轴，重复的同一回执只计一次。
- 缺件报告未覆盖区段；同版同覆盖却数值不同报告 `conflicting-results`，版本不符报告 `incompatible-input-version`。
- 每条回执附带分配日志，记录每项临时量的存续区间与峰值，可离线回放复核；记录缺失、峰值不符或任一端超额都不标为成功。
- 端点与接收方都以精确的二进制有理数累积部分和，因此单个端点精确部分和可以超出普通浮点范围，而整批读数仍按指定轴顺序一次性舍入到二进制64。

```python
from tensorfrontier import deliver, run_endpoint

west = run_endpoint(order, "west", {"A": A, "B": B})   # 只拿工单授予的版本
east = run_endpoint(order, "east", {"C": C, "D": D})
delivery = deliver(order, west.receipts + east.receipts)
assert delivery.ok
```
