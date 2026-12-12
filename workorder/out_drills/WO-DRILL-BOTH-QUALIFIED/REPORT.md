# 工单认证报告 · WO-DRILL-BOTH-QUALIFIED

**分支演练：两种设备分配都合格，各自满足同一集中参考的误差上限且区间覆盖实际误差**

- 工单规格：`/workspace/workorder/data/workorder_both_qualified.json`（schema `tf-workorder/1`）
- 输出轴顺序：`['b', 'a']`，共 4 个输出坐标
- 验收小网输入：`tensorfrontier.demo.example()` 的精确整数记录（规格内嵌副本已与库记录逐值核对）
- 集中参照：对精确输入做全轴整数收缩得到的精确数学结果（并与 `tensorfrontier.reference.evaluate` 交叉核对）

## 1. 集中精确参照与逐坐标误差上限

| 坐标 # | 坐标 (轴=取值) | 精确参照 y* | 绝对误差上限 τ |
| --- | --- | ---: | ---: |
| 0 | (b=0,a=0) | -21 | 1 |
| 1 | (b=0,a=1) | 12 | 1 |
| 2 | (b=1,a=0) | -26 | 1 |
| 3 | (b=1,a=1) | 12 | 1 |

## 2. 允许布置、格式与驻留字节额度

| 布置 | 设备 | 存储格式 | 位宽 (B) | 公开舍入规则 | 计划 | 逻辑峰值 (槽) | 字节额度 (B) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: |
| `BOTH-A-FP16` | `DEV-ALPHA` | `fp16_rne` | 2 | IEEE-754 binary16 storage; round to nearest, ties to even on save/readback | `canonical` | 10 (work 24) | 32 |
| `BOTH-B-FP32` | `DEV-BETA` | `fp32_rne` | 4 | IEEE-754 binary32 storage; round to nearest, ties to even on save/readback | `canonical` | 10 (work 24) | 64 |

> 两个布置使用同一棵经 `tensorfrontier.validate.require` 复核的二叉收缩树，
> 因而现有计划回执（`Plan.peak`/`Plan.work`/成本收据）完全相同；差异只在设备格式位宽
> 与实测回读舍入。字节峰值按库日志的 claim-before-release 事件重建：新结果 claim 时，
> 尚未 release 的旧中间结果与新结果并存计入；原始输入 20 个元素另列，不计入中间驻留额度。

## 3.1 布置 `BOTH-A-FP16`（设备 `DEV-ALPHA` / `fp16_rne`）

**认证状态：`qualified`** — resident bytes within quota and every certified error interval upper bound is within its coordinate limit

### 3.1.1 驻留字节核算（含释放前并存）

- 逻辑临时槽峰值：**10 slots**（日志回放 10，计划收据 10，三者一致：`True`）
- 格式位宽：2 B/元素 → **实际驻留字节峰值：20 B**（额度 32 B → `capacity_ok=True`）
- 峰值并存组成（日志事件 #3）：mask 13：6 槽 × 2 B = 12 B, mask 15：4 槽 × 2 B = 8 B
- 原始输入另列：20 槽 / 40 B（#0 ['a', 'k']=6槽; #1 ['k', 'b']=6槽; #2 ['k', 'p']=6槽; #3 ['p']=2槽），不计入本额度

完整字节时间线（每个 claim/release 事件后的并存缓冲）：

| # | 事件 | mask | 本次槽 | 日志活槽总数 | 驻留字节 | 并存缓冲 (mask:槽→字节) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | claim | 12 | 3 | 3 | 6 | 12:3→6B |
| 1 | claim | 13 | 6 | 9 | 18 | 12:3→6B; 13:6→12B |
| 2 | release | 12 | 3 | 6 | 12 | 13:6→12B |
| 3 | claim | 15 | 4 | 10 | 20 | 13:6→12B; 15:4→8B |
| 4 | release | 13 | 6 | 4 | 8 | 15:4→8B |

### 3.1.2 实际回读输出与逐坐标误差区间

回读值由回报格式工件的位模式解码得到（每个中间节点先按公开规则舍入、写 `tf-handoff/1`
JSON、再从磁盘读回解码，下一节点只消费读回值）。区间为公开舍入半径在完整收缩图上做精确
有理数区间传播得到的严格包络映射出的绝对误差区间；`覆盖` 列断言精确仿真误差落在区间内。

| 坐标 | 精确参照 y* | 实际回读 ŷ（精确） | 根位模式 | 实测绝对误差 e（精确） | 可复核误差区间 [lo, hi]（十进制） | 区间上界≤τ | 覆盖实际误差 |
| --- | ---: | ---: | --- | ---: | --- | :---: | :---: |
| 0 (b=0,a=0) | -21 | -21 | `0xcd40` | 0 (0) | [0, 0.028320312] (0–0.0283203) | 是 (τ=1) | 是 |
| 1 (b=0,a=1) | 12 | 12 | `0x4a00` | 0 (0) | [0, 0.0234375] (0–0.0234375) | 是 (τ=1) | 是 |
| 2 (b=1,a=0) | -26 | -26 | `0xce80` | 0 (0) | [0, 0.033203125] (0–0.0332031) | 是 (τ=1) | 是 |
| 3 (b=1,a=1) | 12 | 12 | `0x4a00` | 0 (0) | [0, 0.03125] (0–0.03125) | 是 (τ=1) | 是 |

证书自检：区间覆盖全部实际误差=`True`；区间上界全部满足 τ=`True`；精确误差全部满足 τ=`True`。
- 舍入器交叉核对：fp16_rne: 3507 exact round-trip/struct comparisons, mismatches=0
- 舍入器交叉核对：fp32_rne: 4000 exact round-trip/struct comparisons, mismatches=0

所有中间/输出存储点的舍入均未改变数值（精确输入直接参与收缩；该网数值均为
该格式可精确表示的小整数），故实测回读与精确参照逐坐标相同；上表非退化区间来自
公开舍入规则的最坏包络传播，而非舍入实际发生。

根输出回报工件：`handoff/BOTH-A-FP16/step_03_mask1111.json`；独立回读副本：`readback/BOTH-A-FP16_output.json`；handoff 文件 3 个，清单见回执 JSON。

## 3.2 布置 `BOTH-B-FP32`（设备 `DEV-BETA` / `fp32_rne`）

**认证状态：`qualified`** — resident bytes within quota and every certified error interval upper bound is within its coordinate limit

### 3.2.1 驻留字节核算（含释放前并存）

- 逻辑临时槽峰值：**10 slots**（日志回放 10，计划收据 10，三者一致：`True`）
- 格式位宽：4 B/元素 → **实际驻留字节峰值：40 B**（额度 64 B → `capacity_ok=True`）
- 峰值并存组成（日志事件 #3）：mask 13：6 槽 × 4 B = 24 B, mask 15：4 槽 × 4 B = 16 B
- 原始输入另列：20 槽 / 80 B（#0 ['a', 'k']=6槽; #1 ['k', 'b']=6槽; #2 ['k', 'p']=6槽; #3 ['p']=2槽），不计入本额度

完整字节时间线（每个 claim/release 事件后的并存缓冲）：

| # | 事件 | mask | 本次槽 | 日志活槽总数 | 驻留字节 | 并存缓冲 (mask:槽→字节) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | claim | 12 | 3 | 3 | 12 | 12:3→12B |
| 1 | claim | 13 | 6 | 9 | 36 | 12:3→12B; 13:6→24B |
| 2 | release | 12 | 3 | 6 | 24 | 13:6→24B |
| 3 | claim | 15 | 4 | 10 | 40 | 13:6→24B; 15:4→16B |
| 4 | release | 13 | 6 | 4 | 16 | 15:4→16B |

### 3.2.2 实际回读输出与逐坐标误差区间

回读值由回报格式工件的位模式解码得到（每个中间节点先按公开规则舍入、写 `tf-handoff/1`
JSON、再从磁盘读回解码，下一节点只消费读回值）。区间为公开舍入半径在完整收缩图上做精确
有理数区间传播得到的严格包络映射出的绝对误差区间；`覆盖` 列断言精确仿真误差落在区间内。

| 坐标 | 精确参照 y* | 实际回读 ŷ（精确） | 根位模式 | 实测绝对误差 e（精确） | 可复核误差区间 [lo, hi]（十进制） | 区间上界≤τ | 覆盖实际误差 |
| --- | ---: | ---: | --- | ---: | --- | :---: | :---: |
| 0 (b=0,a=0) | -21 | -21 | `0xc1a80000` | 0 (0) | [0, 0.000003457] (0–3.45707e-06) | 是 (τ=1) | 是 |
| 1 (b=0,a=1) | 12 | 12 | `0x41400000` | 0 (0) | [0, 0.000002861] (0–2.86102e-06) | 是 (τ=1) | 是 |
| 2 (b=1,a=0) | -26 | -26 | `0xc1d00000` | 0 (0) | [0, 0.000004053] (0–4.05312e-06) | 是 (τ=1) | 是 |
| 3 (b=1,a=1) | 12 | 12 | `0x41400000` | 0 (0) | [0, 0.000003815] (0–3.8147e-06) | 是 (τ=1) | 是 |

证书自检：区间覆盖全部实际误差=`True`；区间上界全部满足 τ=`True`；精确误差全部满足 τ=`True`。
- 舍入器交叉核对：fp16_rne: 3507 exact round-trip/struct comparisons, mismatches=0
- 舍入器交叉核对：fp32_rne: 4000 exact round-trip/struct comparisons, mismatches=0

所有中间/输出存储点的舍入均未改变数值（精确输入直接参与收缩；该网数值均为
该格式可精确表示的小整数），故实测回读与精确参照逐坐标相同；上表非退化区间来自
公开舍入规则的最坏包络传播，而非舍入实际发生。

根输出回报工件：`handoff/BOTH-B-FP32/step_03_mask1111.json`；独立回读副本：`readback/BOTH-B-FP32_output.json`；handoff 文件 3 个，清单见回执 JSON。

## 4. 截止核对与工单裁决

- 停止信号：`BUNDLE-WO-DRILL-BOTH-QUALIFIED`（bundle drill run complete）
- 截止时已收到的终端认证回执：['BOTH-A-FP16', 'BOTH-B-FP32']

### 裁决：**交付合格布置（`DELIVER`）**

> at least one arrangement has a terminal qualified receipt with certified error intervals supporting every coordinate limit

**交付布置：**
- `BOTH-A-FP16`（DEV-ALPHA / fp16_rne，字节峰值 20 B ≤ 额度 32 B）；回读输出（轴序 ['b', 'a']）：c0=-21, c1=12, c2=-26, c3=12
- `BOTH-B-FP32`（DEV-BETA / fp32_rne，字节峰值 40 B ≤ 额度 64 B）；回读输出（轴序 ['b', 'a']）：c0=-21, c1=12, c2=-26, c3=12

## 5. 复跑方式

```sh
cd /workspace
python3 -m workorder.cli run --spec /workspace/workorder/data/workorder_both_qualified.json --out /workspace/workorder/out_drills/WO-DRILL-BOTH-QUALIFIED
python3 -m workorder.cli selftest
```

机器可读产物：`receipts/<arr>.json`（完整回执）、`verdict.json`（裁决）、
`handoff/<arr>/*.json`（回报格式保存/读回工件）、`readback/`。
