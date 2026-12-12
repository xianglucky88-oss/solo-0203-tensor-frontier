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

执行内核以精确缩放整数核算中间结果：某一步的数学值越出普通浮点读数范围时，只要最终结果可表示，任意合法收缩树都交付同一个正确舍入的值。

```python
from tensorfrontier import handover, resume

# 值班员在指定算子（以操作数子集掩码标识）完成后交班
artifact = handover(network, executable, mask)
payload = artifact.pack()            # 交接件字节，不含全量原输入
# 接收端凭同版原输入与交接件沿原计划接续，按实际收到字节核对工单限额
result = resume(network, executable, payload, limit=len(payload))
```

## 输入和运行边界

输入为 1 至 8 个具有唯一轴名的稠密张量。同名轴跨操作数共享维度，输出指定保留轴及顺序。优化在二叉子集计划中追踪算术工作量和逻辑临时元素槽位两个维度。输入槽单独记录；临时峰值包含新分配的输出且区分透传。槽数是逻辑模型，Python 堆、CUDA 或设备峰值不在该指标内。

交接件只携带仍在驻留的中间结果、分配账本与输入版次摘要；缺件、输入版次不一致与超出工单字节限额分别拒绝。连续执行与交接续跑共用同一临时槽上限，峰值均可由执行回执的日志回放核对。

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
| `python3 -m tensorfrontier.demo extreme` | 中间步骤越界但终值可表示时，不同收缩树交付同一正确舍入结果 |
| `python3 -m tensorfrontier.demo handover` | 指定算子完成后交班，接收端凭交接件与同版输入沿原计划接续 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。
