# 工单答复：具名张量收缩的设备布置、实测回读与逐坐标误差认证

**工单：WO-TF-20261212-01　裁决：`DELIVER`（交付合格布置）——交付 `ALLOC_ALPHA_FP16`（设备 `DEV-ALPHA`，格式 `fp16_rne`，规范二叉计划 T0）。**

该布置实际回读输出为 **`[-21, 12, -26, 12]`**（轴序 `("b","a")`，坐标顺序 `(b=0,a=0),(b=0,a=1),(b=1,a=0),(b=1,a=1)`），与精确数学参照逐坐标相同；四个坐标的实测绝对误差均为 **0**，可复核严格区间上界分别为 `29/1024、3/128、17/512、1/32`（≈0.0283、0.0234、0.0332、0.0313），全部远小于逐坐标上限 τ=1。

另一布置 `ALLOC_BETA_FP32` 与前者**共享完全相同的逻辑计划回执**（同一棵树、逻辑峰值 10 槽、work 24），但 fp32 位宽使释放前并存字节峰值达 **40 B > 额度 32 B**，已核实超出驻留额度（`capacity_exceeded`）；其补充回读数值同样精确，但不获得交付认证。

---

## 0. 工单数据的出处与可替换性

本环境中除任务提示与 `tensorfrontier/` 仓库外没有附带独立工单文件；任务所说“验收小网的输入有精确记录”对应仓库固定验收样例 `tensorfrontier.demo.example()`（十个 workflow 检查共用的固定输入，整数精确字面量）。我据此把工单要求的全部参数——允许布置、设备可用格式与公开舍入规则、实际驻留字节额度、逐坐标误差上限——显式编码为机器可读工单 `workorder/data/workorder.json`，并构建了**规格驱动**的认证引擎 `workorder/`：若核验方持有另一套同 schema 工单，只需替换该 JSON 即可用同一套代码重新认证（`python3 -m workorder.cli run --spec <工单> --out <目录>`）。

所有数字均由标准库 Python（3.11.2，仅依赖仓库自身）实际执行产生，并经两套独立检查：引擎自检 78 项断言；对盘上产物的独立复核每套 174 项检查全部通过；fp16/fp32 精确舍入仿真与 `struct` 数万例随机比对零不一致；仓库原有十个 demo 工作流仍全部 `PASS`（未改动 `tensorfrontier/` 任何文件）。

## 1. 验收小网与集中精确参照

精确记录的四个稠密张量（`tensorfrontier/demo.py:22-28`）：

| 操作数 | 轴 | 形状 | 精确记录值（行主序） |
| --- | --- | --- | --- |
| A | `("a","k")` | (2,3) | `[1, 0, 2, 4, 1, -1]` |
| B | `("k","b")` | (3,2) | `[1, 2, 3, 4, 5, 6]` |
| C | `("k","p")` | (3,2) | `[0, 1, 1, 0, 0, 2]` |
| D | `("p",)` | (2,) | `[2, -1]` |

输出轴序 `("b","a")`（形状 (2,2)，4 个坐标）。用精确整数全轴枚举（`workorder/workorder.py:exact_integer_reference`）得到集中参照，并与库独立 oracle `tensorfrontier.reference.evaluate` 交叉一致：

| 坐标 # | 坐标 | 精确数学结果 y* |
| ---: | --- | ---: |
| 0 | `(b=0, a=0)` | **-21** |
| 1 | `(b=0, a=1)` | **12** |
| 2 | `(b=1, a=0)` | **-26** |
| 3 | `(b=1, a=1)` | **12** |

## 2. 允许布置与可执行计划

工单列出两个允许布置，二者选用同一棵经 `tensorfrontier.validate.require` 复核、也是 `planner.optimize` 唯一 Pareto 极点的规范树 T0（`bind(network, 大预算)` 所选；逻辑成本回执完全相同）：

```
R(b,a) = Σ_k B(k,b) · AK(a,k)
AK(a,k) = A(a,k) · K(k)                       # 轴域 {a,k} 无归约，按 k 广播逐元素乘
K(k)    = Σ_p C(k,p) · D(p)
```

后序执行三步（与 `tensorfrontier/schedule.py` 一致）：

| 步 | 节点 mask | 结果轴 | 产出槽数 held | 说明 |
| --- | ---: | --- | ---: | --- |
| 1 | 12 (`C·D`) | `("k",)` | 3 | K = (-1, 2, -2) |
| 2 | 13 (`A·K`) | `("a","k")` | 6 | AK = (-1,0,-4, -4,2,2) |
| 3 | 15 (`B·AK`) | `("b","a")` | 4 | R = (-21, 12, -26, 12) |

计划回执：`Plan(mask=15, axes=('b','a'), work=24, peak=10, held=4, 左=B(leaf mask=2), 右=Plan13(…))`；两棵布置的树签名逐字段相等（回执 JSON `plan.signature`）。

| 布置 | 设备 | 存储格式（公开舍入规则） | 位宽 | 计划 | 字节额度 |
| --- | --- | --- | ---: | --- | ---: |
| `ALLOC_ALPHA_FP16` | `DEV-ALPHA`（甲） | `fp16_rne`：IEEE-754 binary16（1+5+10），保存/读回就近舍入、偶优先 | 2 B | T0 | **32 B** |
| `ALLOC_BETA_FP32` | `DEV-BETA`（乙） | `fp32_rne`：IEEE-754 binary32（1+8+23），RNE | 4 B | T0 | **32 B** |

引擎对每个节点执行：精确有理数收缩（在已读回的子张量值上）→ 按格式规则舍入 → 写 `tf-handoff/1` 回报格式 JSON（含每个标量的位模式十六进制与精确值）→ 从磁盘读回并按位解码 → 父节点只使用读回值。主布置的三个中间/输出工件见 `workorder/out/handoff/ALLOC_ALPHA_FP16/step_01..03_*.json`，根输出另有独立回读副本 `workorder/out/readback/ALLOC_ALPHA_FP16_output.json`。

## 3. 实际驻留字节额度判定（释放前并存，原始输入另列）

字节账直接由库执行产生的分配日志 `Result.journal`（并经 `tensorfrontier.ledger.replay` 回放一致：峰值 10、末尾仅剩 `{15: 4}`）按事件重建；每条 claim 发生在子旧结果 release **之前**，故峰值事件天然包含“新结果 + 尚未释放的旧中间结果”。

### 3.1 交付布置 `ALLOC_ALPHA_FP16`（fp16，2 B/槽）——峰值 20 B ≤ 32 B，**容量通过**

| 日志事件 | 事件 | mask | 本次收费槽 | 日志活槽总数 | 驻留字节 | 并存缓冲构成 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | claim | 12 (K) | 3 | 3 | 6 | K 3×2=6 |
| 1 | claim | 13 (AK) | 6 | 9 | 18 | K 3×2=6 **+ AK 6×2=12** |
| 2 | release | 12 | 3 | 6 | 12 | AK 6×2=12 |
| 3 | **claim** | 15 (R) | 4 | **10** | **20（峰值）** | **AK 6×2=12（旧，未释放）+ R 4×2=8（新）** |
| 4 | release | 13 | 6 | 4 | 8 | R 4×2=8（仅输出缓存） |

原始输入**另列**：A/B/C/D 共 20 槽，按 fp16 计 40 B（A 6、B 6、C 6、D 2），属外部拥有输入，不计入本工单的中间驻留额度。额度余量 12 B。

### 3.2 另一布置 `ALLOC_BETA_FP32`（fp32，4 B/槽）——峰值 40 B > 32 B，**容量已核实超限**

同一日志、同一并存结构，仅位宽不同：事件 1 已达 36 B（K 12 + AK 24）；事件 3 峰值 **40 B = AK 6×4=24 + R 4×4=16**，超过额度 8 B。原始输入另列 20 槽 / 80 B。该回执状态为 `capacity_exceeded`（终局判定，非未完成查验）。

> 这正是“相同逻辑元素峰值（10 槽）、现有计划回执无法区分”的两个结果：库 `Plan` 收据只含槽数与工作量，字节差异来自格式位宽在 claim-before-release 并存点的实际计费。

## 4. 实际回读输出与每坐标绝对误差的可复核区间

区间构造（可复核、严格覆盖）：对每个存储点按公开舍入规则取本地舍入半径 ρ=网格步长/2（RNE 下 `|r(x)−x|≤ρ`，已用精确 Fraction 实现并与 `struct` 核对），在完整 T0 图上用精确有理区间算术（加减乘、端点取 min/max）传播这些包络，得到根回读值的严格包络 Y_c；再映射为绝对误差区间 `[d_c, D_c]`（y* 到 Y_c 的距离与远端距离）。位级精确仿真给出的实测误差 e_c 被逐条断言落在区间内；验收采用保守准则 **D_c ≤ τ_c**（区间支持验收），同时报告精确误差。`workorder/recheck.py` 会从盘上工件独立重算同一区间端点并要求逐分数相等（174 项检查之一）。

### 4.1 交付布置 `ALLOC_ALPHA_FP16`（实际回读）

中间交接的实测位模式（全部为精确小整数，舍入未改变任何值）：

- K=`(-1, 2, -2)` → fp16 位 `0xbc00, 0x4000, 0xc000`；
- AK=`(-1,0,-4, -4,2,2)`（轴序 `("a","k")`）→ `0xbc00,0x0000,0xc400, 0xc400,0x4000,0x4000`；
- 根输出 R（轴序 `("b","a")`）：

| 坐标 | y* | 回读 ŷ（位模式） | 实测绝对误差 e（精确） | 可复核误差区间 `[d, D]`（精确分数） | 区间十进制 | τ | 区间上界≤τ | e∈区间 |
| --- | ---: | --- | ---: | --- | --- | ---: | :---: | :---: |
| 0 `(b=0,a=0)` | -21 | **-21** `0xcd40` | **0** | `[0, 29/1024]` | `[0, 0.0283203125]` | 1 | 是 | 是 |
| 1 `(b=0,a=1)` | 12 | **12** `0x4a00` | **0** | `[0, 3/128]` | `[0, 0.0234375]` | 1 | 是 | 是 |
| 2 `(b=1,a=0)` | -26 | **-26** `0xce80` | **0** | `[0, 17/512]` | `[0, 0.033203125]` | 1 | 是 | 是 |
| 3 `(b=1,a=1)` | 12 | **12** `0x4a00` | **0** | `[0, 1/32]` | `[0, 0.03125]` | 1 | 是 | 是 |

区间上界可手工复核：例如 c0 的预算为 K 的 k0 半径 1/2048 经系数 1 与节点舍入、AK 的 k2 路径（系数 2、根系数 5）等累加，根包络半径恰为 `29/1024`（报告 receipt `coordinate_certificates[0].certified_error_interval` 含分子分母与完整值包络）。所有存储点舍入增量均为 0——该网数值均为 fp16 可精确表示的小整数（|v|≤26，远小于 fp16 精确整数界 2048），故非退化区间来自公开规则的最坏包络而非实际舍入。

### 4.2 超限布置 `ALLOC_BETA_FP32` 的补充回读（不参与交付）

按“换设备后按新格式和实测回读重新认证”，该布置也完成了完整回读与区间认证，证据在其回执中：根位模式 `0xc1a80000, 0x41400000, 0xc1d00000, 0x41400000`，回读同样为 `[-21,12,-26,12]`，精确误差全 0；区间上界依次为 `29/2²³≈3.4571e-6`、`3/2²⁰≈2.8610e-6`、`17/2²²≈4.0531e-6`、`1/2¹⁸≈3.8147e-6`，均满足 τ=1。但其容量门已失败，状态终局为 `capacity_exceeded`，数值合格不能挽救驻留超限。

## 5. 截止回执核对与工单裁决

本次本地核验在两份终端认证回执**均已原子写盘**后发出停止信号 `STOP-LOCAL-RUN-COMPLETE`（记录于 `workorder/out/verdict.json` 的 `cutoff`）：

- 已收到终端回执：`ALLOC_ALPHA_FP16=qualified`、`ALLOC_BETA_FP32=capacity_exceeded`；
- 无缺失/未完成回执，`receipts_pending=[]`；
- 裁决器（`workorder/adjudicate.py`，严格按工单优先级）命中第一条：**至少一个布置已有合格读数且误差区间支持验收 → `DELIVER`，交付 `ALLOC_ALPHA_FP16`**。

裁决 JSON：`workorder/out/verdict.json`；汇总答案：`workorder/out/answer.json`（根目录另有副本 `/workspace/WORKORDER_ANSWER.json`）；完整中文报告：`workorder/out/REPORT.md`；逐布置完整回执：`workorder/out/receipts/*.json`（含树签名、日志、字节时间线、全部舍入事件、逐坐标证书、自检信息）。

## 6. 四条裁决规则的同引擎演练（证明程序对工单全部分支成立）

`workorder/data/workorder_drills.json` 捆绑三套工单，均经同一引擎执行并通过 `recheck`（各 174 项）：

| 演练工单 | 布置与实测 | 裁决 |
| --- | --- | --- |
| `WO-DRILL-CAPACITY` | fp16 额度 10 B（峰 20）、fp32 额度 24 B（峰 40），双双核实超限 | **容量不足 `CAPACITY_INSUFFICIENT`** |
| `WO-DRILL-PRECISION`（τ=0.5） | 两个 1 B 粗格式均放得下（峰 10 B≤16）：`fp8_e4m3_rne` 回读 `[-20,12,-26,12]`，误差 `[1,0,0,0]`（-21 恰在 20/22 中点，RNE 取偶编码→-20）；`q8_s2_away`（网格步长 2、半数远离零；精确输入，仅中间交接量化）K 的 -1→-2 传播后回读 `[-22,8,-28,4]`，误差 `[1,4,2,8]`；各坐标区间均覆盖实际误差且上界 >0.5 | **精度不足 `PRECISION_INSUFFICIENT`**（所有能放入的布置均核实超误差上限） |
| `WO-DRILL-BOTH-QUALIFIED` | fp16 额度 32（峰 20）与 fp32 额度 64（峰 40）均合格；两者回读都是同一集中参考 `[-21,12,-26,12]`，误差区间各自覆盖实际误差 0 且上界≤τ=1 | **`DELIVER`，两个布置均列为可交付**——满足题述“两种设备分配都合格时，读数各自满足同一集中参考的误差上限，误差区间各自覆盖实际误差” |

截止/未定语义由 `workorder/selftest.py` 第 [6] 组断言覆盖：停止信号只收到部分回执时 → `CERTIFICATION_UNDETERMINED` 并显式列出未定布置（如 `CAP-B-FP32`）；零回执时两个布置均列未定；若合格回执已在截止前到达，则立即 `DELIVER`，其余未完成布置仅作 pending 附注，**未完成查验不计为已判失败**。核验方可随时用 `python3 -m workorder.cli adjudicate --spec <工单> --receipts <回执目录> --stop-signal <信号>` 按实际收到的回执重新核对。

## 7. 可复核性与复跑

```sh
cd /workspace
bash workorder/run_primary.sh
# 等价分步：
python3 -m workorder.cli selftest
python3 -m workorder.cli run     --spec workorder/data/workorder.json        --out workorder/out
python3 -m workorder.cli recheck --spec workorder/data/workorder.json        --out workorder/out
python3 -m workorder.cli run-bundle --spec workorder/data/workorder_drills.json --out workorder/out_drills
```

- 仅依赖 Python 3.11 标准库与本仓库 `tensorfrontier`；未修改库代码。
- 舍入正确性：fp16/fp32 精确 RNE 仿真与 `struct.pack/unpack` 在自检中数万例随机有理值零不一致，且每个保存位模式都能被独立解码回精确值。
- 数值参照：精确整数收缩（无浮点）与库 `reference.evaluate` 双路一致；库十个 demo 工作流复跑全部 `PASS`。
- 盘上复核：`recheck` 只读取规格、回执与 `tf-handoff/1` 工件，重放树、重算每次舍入、独立重算区间端点、回放日志与字节峰、重裁裁决；主工单与三套演练均 `174 checks passed, 0 problems`。

## 8. 交付清单（关键路径）

- 工单（参数的唯一机器可读出处）：`workorder/data/workorder.json`
- 本答复：`/workspace/WORKORDER_ANSWER.md`；机器可读摘要：`/workspace/WORKORDER_ANSWER.json`
- 完整中文报告：`workorder/out/REPORT.md`
- 裁决与答案：`workorder/out/verdict.json`、`workorder/out/answer.json`
- 认证回执：`workorder/out/receipts/ALLOC_ALPHA_FP16.json`（合格）、`ALLOC_BETA_FP32.json`（容量超限）
- 回报格式保存/读回工件：`workorder/out/handoff/<布置>/step_01_mask1100.json`（K）、`step_02_mask1101.json`（AK）、`step_03_mask1111.json`（R）；根读回副本 `workorder/out/readback/<布置>_output.json`
- 引擎与核验工具：`workorder/{formats,workorder,device,adjudicate,report,recheck,selftest,cli}.py`，说明见 `workorder/README.md`
- 分支演练产物：`workorder/out_drills/WO-DRILL-{CAPACITY,PRECISION,BOTH-QUALIFIED}/` 与 `bundle_summary.json`

**最终交付：可执行布置 `ALLOC_ALPHA_FP16`（DEV-ALPHA / fp16_rne / T0 规范树，20 B 驻留峰值 ≤ 32 B 额度）；实际回读输出 `(-21, 12, -26, 12)`；四坐标绝对误差精确为 0，可复核区间分别为 `[0, 29/1024]、[0, 3/128]、[0, 17/512]、[0, 1/32]`，均支持 τ=1 的验收。**
