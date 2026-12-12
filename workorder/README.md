# workorder — 设备分批张量收缩的布置、回读与误差认证

在 `tensorfrontier` 精确二叉计划/账本之上，实现工单级的设备认证层：

- 同一组具名张量收缩（验收小网 = `tensorfrontier.demo.example` 的 4 个精确整数张量，输出轴序 `("b","a")`，精确参照 `[-21, 12, -26, 12]`）；
- 工单 JSON 声明允许布置、设备可用格式与公开舍入规则、实际驻留字节额度、逐坐标绝对误差上限；
- 按计划树执行：每个中间节点结果按格式舍入 → 以 `tf-handoff/1` 回报格式写盘（位模式 + 精确值）→ 从磁盘读回解码 → 父节点只消费读回值；根输出同样保存/读回；
- 驻留字节按库 `Result.journal` 的 claim-before-release 事件重建（新结果与未释放旧中间结果并存计入峰值；原始输入另列）；
- 每个坐标给出精确实测误差与**严格有理区间**（公开舍入半径在完整收缩图上做 Fraction 区间传播，区间端点可被独立重算，并断言覆盖精确误差）；
- 裁决器实现工单的四条规则：`DELIVER` / `CAPACITY_INSUFFICIENT` / `PRECISION_INSUFFICIENT` / `CERTIFICATION_UNDETERMINED`（截止时只核对已收到的终端回执，未完成查验列为未定布置）。

## 运行

```sh
cd /workspace
bash workorder/run_primary.sh                 # 一键：自检 + 主工单 + 独立复核 + 三个分支演练
# 或分步：
python3 -m workorder.cli selftest             # 78 项断言（舍入器 vs struct、全部分支）
python3 -m workorder.cli run --spec workorder/data/workorder.json --out workorder/out
python3 -m workorder.cli recheck --spec workorder/data/workorder.json --out workorder/out
python3 -m workorder.cli run-bundle --spec workorder/data/workorder_drills.json --out workorder/out_drills
python3 -m workorder.cli adjudicate --spec workorder/data/workorder.json --receipts workorder/out/receipts
```

## 目录

| 路径 | 职责 |
| --- | --- |
| `data/workorder.json` | 主工单 WO-TF-20261212-01（两个同峰布置：Alpha/fp16/2B 额度 32B；Beta/fp32/4B 额度 32B；τ=1） |
| `data/workorder_capacity.json` | 容量不足分支演练（两布置均超字节额度） |
| `data/workorder_precision.json` | 精度不足分支演练（fp8-e4m3、s8 网格步长 2，τ=0.5） |
| `data/workorder_both_qualified.json` | 两布置都合格分支（fp16 额度 32 / fp32 额度 64） |
| `formats.py` | fp16/fp32/fp8-e4m3/s8-grid 精确 RNE/away 舍入与位模式编解码；fp16/fp32 与 `struct` 数万例交叉核对 |
| `workorder.py` | 工单 schema 校验、精确整数参照 oracle、计划解析与树签名（复用 `network/compile`、`planner/optimize`、`validate/require`） |
| `device.py` | 格式感知执行、handoff 写/读回、有理区间证书、字节时间线、回执 |
| `adjudicate.py` | 截止感知的四态裁决 |
| `report.py` | 中文 Markdown 报告渲染 |
| `recheck.py` | 核验方独立复核：只凭盘上规格/回执/handoff 工件重算收缩、舍入、区间端点、字节峰值与裁决（每套产物 174 项检查） |
| `selftest.py` | 引擎与协议分支自检 |
| `out/` | 主工单产物：`REPORT.md`、`answer.json`、`verdict.json`、`receipts/*.json`、`handoff/...`、`readback/...` |
| `out_drills/` | 三个分支演练的同类产物与 `bundle_summary.json` |

## 主工单结论（详见 `/workspace/WORKORDER_ANSWER.md` 与 `out/REPORT.md`）

- `ALLOC_ALPHA_FP16`（DEV-ALPHA + fp16_rne + 同一规范树 T0）：字节峰值 **20 B ≤ 32 B**；回读 `[-21, 12, -26, 12]`，精确误差全 0；逐坐标区间上界 ≤ 29/1024 ≈ 0.0283 ≪ τ=1 → **qualified，交付**。
- `ALLOC_BETA_FP32`（DEV-BETA + fp32_rne + 同一 T0，逻辑峰值同为 10 槽、计划回执逐字节相同）：字节峰值 **40 B > 32 B**（根节点并存：AK 6 槽×4=24 B + 输出 4 槽×4=16 B）→ **capacity_exceeded**。其补充数值回读也精确，但不构成可交付认证。
- 裁决：**DELIVER `ALLOC_ALPHA_FP16`**；截止信号 `STOP-LOCAL-RUN-COMPLETE` 时两份终端回执均已收到，无未定布置。
