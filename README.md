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
| `python3 -m tensorfrontier.demo correction` | delta-only 加性更正：首份必交付单输入工单、两输入联合交叉项、两种回执分配、双上限举证、冲突/待定与微小变化保号 |

每个命令以固定输入执行实际入口并检查结果，成功打印 `PASS`。目前以运行样例和算法参考器验证，完整测试套件延后建设。更正交付子系统另有 31 项 `unittest`（见下文）。

## 加性更正的增量交付（corrections）

批推理交付后，数据站只补交少量已生效的**加性更正**，未更正的站点无需重交整份输入。`tensorfrontier.corrections` 在既有张量网络之上实现了一条 delta-only 更正交付链：

- **上一版交接档案** `HandoverArchive`：记录版本、网络几何（输入 id/轴/形状、输出轴顺序）、按输出轴行主序排列的上一版发布值，以及接收方留存完整来源的逐输入摘要（`source_digest`，不含输入值）。
- **工单** `WorkOrder`：登记允许更正的 `(input_id, coordinate)` 白名单、接收方档案字节上限 `archive_byte_limit`、独立验收工作进程峰值驻留字节上限 `worker_rss_limit`；首份工单携带 `MandatorySingleInputLoad`，标明必须支持的可行单输入负载与额度。
- **回执** `CorrectionReceipt`：站点、回执身份、目标输入与坐标、有符号加性增量、版次。同一回执身份的相同重送只计一次；同身份不同载荷判为同版冲突；`version` 为空/`pending`/`待定` 等判为待定版次，分别进入 `conflicts` / `pending` 单列，绝不生成零变化交付。
- **档案字节**：`encode_archive` 产出确定性 UTF-8 JSON 信封（仅含回执，无整批输入）；`ArchiveReceiver.receive` 以接收方实际收到的 `len(bytes)` 计数并与上限比较。
- **共同生效**：不同站对同一坐标的有效更正以 `math.fsum` 求和后一次性施加到完整来源，再走 `compile → bind → run` 公共执行路径得到按原样本/输出轴排列的新值；`ChangeRecord` 始终保留 `new - old` 的精确有符号变化，并单独记录指定位数舍入是否相同——舍入相同而变化非零时仍保留符号。
- **独立验收**：`tensorfrontier.correction_worker` 在隔离子进程（`python -I <script>`）中用一次性参考 oracle `reference.evaluate` 重算集中结果，并以 `getrusage`/`/proc/self/status` 水标计量峰值驻留字节；父进程按正常非零相对误差 ≤ `1e-9`、次正规允许一个最小浮点间距核对。
- **超额分类**：档案实测字节超限报 `archive_over_limit`（含 measured/limit/excess/basis）；工作进程驻留超限报 `worker_resident_over_limit`，两类证据相互独立、分别报告。
- **两种回执分配**：`process_batch` 支持「合一归档」与「按输入拆分归档」两种分配，共享去重台账，合并后的集中结果由同一批完整来源经同一独立 worker 核对，二者必须收敛到相同新值与变化。

运行固定的可独立核对场景（首份必交付单输入工单、两输入联合更正与各自单独更正的交叉项差异、多站同坐标求和、重送去重、两类超限、冲突、待定版次、舍入相同的微小正负变化），并在 `deliveries/` 写出档案、交接档案与 `correction_delivery_report.json` / `DELIVERY_REPORT.md`：

```sh
python3 -m tensorfrontier.correction_cli          # 干净的 CLI 入口
python3 -m tensorfrontier.corrections             # 同一流程的模块入口
python3 -m tensorfrontier.demo correction         # 与其他 demo 流一致的入口
python3 -m unittest discover -s tests -v          # 31 项标准库 unittest（亦兼容 pytest）
```

场景中的两输入交互为 `A(s,k)·B(k)`，更正 `A[0,0] += 1` 与 `B[0] += 1`：单独变化分别为 `(+10, 0)` 与 `(+1, +3)`，合计 `(+11, +3)`；联合变化为 `(+12, +3)`，差额正是同一项内的交叉乘积 `δA·δB = 1`，因此联合重算而不是输出端增量相加是必需的。
