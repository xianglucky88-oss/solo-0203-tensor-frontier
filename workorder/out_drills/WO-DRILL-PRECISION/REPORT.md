# 工单认证报告 · WO-DRILL-PRECISION

**分支演练：能放入的布置全部核实超出误差上限 -> 精度不足**

- 工单规格：`/workspace/workorder/data/workorder_precision.json`（schema `tf-workorder/1`）
- 输出轴顺序：`['b', 'a']`，共 4 个输出坐标
- 验收小网输入：`tensorfrontier.demo.example()` 的精确整数记录（规格内嵌副本已与库记录逐值核对）
- 集中参照：对精确输入做全轴整数收缩得到的精确数学结果（并与 `tensorfrontier.reference.evaluate` 交叉核对）

## 1. 集中精确参照与逐坐标误差上限

| 坐标 # | 坐标 (轴=取值) | 精确参照 y* | 绝对误差上限 τ |
| --- | --- | ---: | ---: |
| 0 | (b=0,a=0) | -21 | 0.5 |
| 1 | (b=0,a=1) | 12 | 0.5 |
| 2 | (b=1,a=0) | -26 | 0.5 |
| 3 | (b=1,a=1) | 12 | 0.5 |

## 2. 允许布置、格式与驻留字节额度

| 布置 | 设备 | 存储格式 | 位宽 (B) | 公开舍入规则 | 计划 | 逻辑峰值 (槽) | 字节额度 (B) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: |
| `PREC-A-E4M3` | `DEV-COARSE-E4M3` | `fp8_e4m3_rne` | 1 | OCP-style FP8 E4M3 finite grid (bias 7); round to nearest, ties to even | `canonical` | 10 (work 24) | 16 |
| `PREC-B-S8G2` | `DEV-COARSE-S8G2` | `q8_s2_away` | 1 | signed 8-bit fixed grid, stored value = code*2; nearest grid, ties away from zero | `canonical` | 10 (work 24) | 16 |

> 两个布置使用同一棵经 `tensorfrontier.validate.require` 复核的二叉收缩树，
> 因而现有计划回执（`Plan.peak`/`Plan.work`/成本收据）完全相同；差异只在设备格式位宽
> 与实测回读舍入。字节峰值按库日志的 claim-before-release 事件重建：新结果 claim 时，
> 尚未 release 的旧中间结果与新结果并存计入；原始输入 20 个元素另列，不计入中间驻留额度。

## 3.1 布置 `PREC-A-E4M3`（设备 `DEV-COARSE-E4M3` / `fp8_e4m3_rne`）

**认证状态：`precision_exceeded`** — fitting arrangement but certified interval exceeds tolerance at coordinates [0, 1, 2, 3]

### 3.1.1 驻留字节核算（含释放前并存）

- 逻辑临时槽峰值：**10 slots**（日志回放 10，计划收据 10，三者一致：`True`）
- 格式位宽：1 B/元素 → **实际驻留字节峰值：10 B**（额度 16 B → `capacity_ok=True`）
- 峰值并存组成（日志事件 #3）：mask 13：6 槽 × 1 B = 6 B, mask 15：4 槽 × 1 B = 4 B
- 原始输入另列：20 槽 / 20 B（#0 ['a', 'k']=6槽; #1 ['k', 'b']=6槽; #2 ['k', 'p']=6槽; #3 ['p']=2槽），不计入本额度

完整字节时间线（每个 claim/release 事件后的并存缓冲）：

| # | 事件 | mask | 本次槽 | 日志活槽总数 | 驻留字节 | 并存缓冲 (mask:槽→字节) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | claim | 12 | 3 | 3 | 3 | 12:3→3B |
| 1 | claim | 13 | 6 | 9 | 9 | 12:3→3B; 13:6→6B |
| 2 | release | 12 | 3 | 6 | 6 | 13:6→6B |
| 3 | claim | 15 | 4 | 10 | 10 | 13:6→6B; 15:4→4B |
| 4 | release | 13 | 6 | 4 | 4 | 15:4→4B |

### 3.1.2 实际回读输出与逐坐标误差区间

回读值由回报格式工件的位模式解码得到（每个中间节点先按公开规则舍入、写 `tf-handoff/1`
JSON、再从磁盘读回解码，下一节点只消费读回值）。区间为公开舍入半径在完整收缩图上做精确
有理数区间传播得到的严格包络映射出的绝对误差区间；`覆盖` 列断言精确仿真误差落在区间内。

| 坐标 | 精确参照 y* | 实际回读 ŷ（精确） | 根位模式 | 实测绝对误差 e（精确） | 可复核误差区间 [lo, hi]（十进制） | 区间上界≤τ | 覆盖实际误差 |
| --- | ---: | ---: | --- | ---: | --- | :---: | :---: |
| 0 (b=0,a=0) | -21 | -20 | `0xda` | 1 (1) | [0, 3.625] (0–3.625) | 否 (τ=0.5) | 是 |
| 1 (b=0,a=1) | 12 | 12 | `0x54` | 0 (0) | [0, 3] (0–3) | 否 (τ=0.5) | 是 |
| 2 (b=1,a=0) | -26 | -26 | `0xdd` | 0 (0) | [0, 4.25] (0–4.25) | 否 (τ=0.5) | 是 |
| 3 (b=1,a=1) | 12 | 12 | `0x54` | 0 (0) | [0, 4] (0–4) | 否 (τ=0.5) | 是 |

证书自检：区间覆盖全部实际误差=`True`；区间上界全部满足 τ=`False`；精确误差全部满足 τ=`False`。

发生实际舍入改变的存储点（1 个）：

| 节点 mask | 坐标 | 舍入前精确值 | 保存/读回值 | 舍入增量 | 位模式 |
| ---: | --- | ---: | ---: | ---: | --- |
| 15 | 0 {'b': 0, 'a': 0} | -21 | -20 | 1 | `0xda` |

根输出回报工件：`handoff/PREC-A-E4M3/step_03_mask1111.json`；独立回读副本：`readback/PREC-A-E4M3_output.json`；handoff 文件 3 个，清单见回执 JSON。

## 3.2 布置 `PREC-B-S8G2`（设备 `DEV-COARSE-S8G2` / `q8_s2_away`）

**认证状态：`precision_exceeded`** — fitting arrangement but certified interval exceeds tolerance at coordinates [0, 1, 2, 3]

### 3.2.1 驻留字节核算（含释放前并存）

- 逻辑临时槽峰值：**10 slots**（日志回放 10，计划收据 10，三者一致：`True`）
- 格式位宽：1 B/元素 → **实际驻留字节峰值：10 B**（额度 16 B → `capacity_ok=True`）
- 峰值并存组成（日志事件 #3）：mask 13：6 槽 × 1 B = 6 B, mask 15：4 槽 × 1 B = 4 B
- 原始输入另列：20 槽 / 20 B（#0 ['a', 'k']=6槽; #1 ['k', 'b']=6槽; #2 ['k', 'p']=6槽; #3 ['p']=2槽），不计入本额度

完整字节时间线（每个 claim/release 事件后的并存缓冲）：

| # | 事件 | mask | 本次槽 | 日志活槽总数 | 驻留字节 | 并存缓冲 (mask:槽→字节) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | claim | 12 | 3 | 3 | 3 | 12:3→3B |
| 1 | claim | 13 | 6 | 9 | 9 | 12:3→3B; 13:6→6B |
| 2 | release | 12 | 3 | 6 | 6 | 13:6→6B |
| 3 | claim | 15 | 4 | 10 | 10 | 13:6→6B; 15:4→4B |
| 4 | release | 13 | 6 | 4 | 4 | 15:4→4B |

### 3.2.2 实际回读输出与逐坐标误差区间

回读值由回报格式工件的位模式解码得到（每个中间节点先按公开规则舍入、写 `tf-handoff/1`
JSON、再从磁盘读回解码，下一节点只消费读回值）。区间为公开舍入半径在完整收缩图上做精确
有理数区间传播得到的严格包络映射出的绝对误差区间；`覆盖` 列断言精确仿真误差落在区间内。

| 坐标 | 精确参照 y* | 实际回读 ŷ（精确） | 根位模式 | 实测绝对误差 e（精确） | 可复核误差区间 [lo, hi]（十进制） | 区间上界≤τ | 覆盖实际误差 |
| --- | ---: | ---: | --- | ---: | --- | :---: | :---: |
| 0 (b=0,a=0) | -21 | -22 | `0xf5` | 1 (1) | [0, 21] (0–21) | 否 (τ=0.5) | 是 |
| 1 (b=0,a=1) | 12 | 8 | `0x04` | 4 (4) | [0, 22] (0–22) | 否 (τ=0.5) | 是 |
| 2 (b=1,a=0) | -26 | -28 | `0xf2` | 2 (2) | [0, 27] (0–27) | 否 (τ=0.5) | 是 |
| 3 (b=1,a=1) | 12 | 4 | `0x02` | 8 (8) | [0, 31] (0–31) | 否 (τ=0.5) | 是 |

证书自检：区间覆盖全部实际误差=`True`；区间上界全部满足 τ=`False`；精确误差全部满足 τ=`False`。

发生实际舍入改变的存储点（1 个）：

| 节点 mask | 坐标 | 舍入前精确值 | 保存/读回值 | 舍入增量 | 位模式 |
| ---: | --- | ---: | ---: | ---: | --- |
| 12 | 0 {'k': 0} | -1 | -2 | -1 | `0xff` |

根输出回报工件：`handoff/PREC-B-S8G2/step_03_mask1111.json`；独立回读副本：`readback/PREC-B-S8G2_output.json`；handoff 文件 3 个，清单见回执 JSON。

## 4. 截止核对与工单裁决

- 停止信号：`BUNDLE-WO-DRILL-PRECISION`（bundle drill run complete）
- 截止时已收到的终端认证回执：['PREC-A-E4M3', 'PREC-B-S8G2']

### 裁决：**精度不足（`PRECISION_INSUFFICIENT`）**

> at least one arrangement fits the byte quota, but every fitting arrangement was verified (interval upper bound) beyond its per-coordinate absolute error limit


## 5. 复跑方式

```sh
cd /workspace
python3 -m workorder.cli run --spec /workspace/workorder/data/workorder_precision.json --out /workspace/workorder/out_drills/WO-DRILL-PRECISION
python3 -m workorder.cli selftest
```

机器可读产物：`receipts/<arr>.json`（完整回执）、`verdict.json`（裁决）、
`handoff/<arr>/*.json`（回报格式保存/读回工件）、`readback/`。
