"""Render the certification answer as a reviewable Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .formats import fraction_display


def _f(x: dict[str, Any] | None, digits: int = 9) -> str:
    if not x:
        return "-"
    from fractions import Fraction as F

    return fraction_display(F(x["num"], x["den"]), digits)


def _coord_name(cert: dict[str, Any]) -> str:
    c = cert["coordinate"]
    return "(" + ",".join(f"{k}={v}" for k, v in c.items()) + ")"


def render_report(wo, receipts: dict[str, dict[str, Any]], verdict: dict[str, Any], *,
                   spec_path: Path, out_dir: Path) -> str:
    lines: list[str] = []
    w = lines.append

    w(f"# 工单认证报告 · {wo.work_order_id}")
    w("")
    if wo.title:
        w(f"**{wo.title}**")
        w("")
    w(f"- 工单规格：`{spec_path}`（schema `tf-workorder/1`）")
    w(f"- 输出轴顺序：`{list(wo.output_axes)}`，共 {len(wo.tolerances)} 个输出坐标")
    w("- 验收小网输入：`tensorfrontier.demo.example()` 的精确整数记录（规格内嵌副本已与库记录逐值核对）")
    w("- 集中参照：对精确输入做全轴整数收缩得到的精确数学结果（并与 `tensorfrontier.reference.evaluate` 交叉核对）")
    w("")

    # ---- reference table -------------------------------------------------
    w("## 1. 集中精确参照与逐坐标误差上限")
    w("")
    w("| 坐标 # | 坐标 (轴=取值) | 精确参照 y* | 绝对误差上限 τ |")
    w("| --- | --- | ---: | ---: |")
    for cert0 in receipts[wo.arrangements[0].arr_id]["coordinate_certificates"] if wo.arrangements else []:
        w(
            f"| {cert0['coordinate_index']} | {_coord_name(cert0)} | "
            f"{cert0['reference_exact']} | {cert0['absolute_tolerance']:g} |"
        )
    # In case there are no receipts, derive from raw coordinates/tolerances.
    if not wo.arrangements or wo.arrangements[0].arr_id not in receipts:
        from .workorder import build_network, coordinate_table, exact_integer_reference

        network, operands = build_network(wo)
        exact = exact_integer_reference(operands, wo.output_axes)
        for row in coordinate_table(network, wo.output_axes):
            ci = row["index"]
            w(f"| {ci} | {_coord_name({'coordinate': row['coord']})} | {exact[ci]} | {wo.tolerances[ci]:g} |")
    w("")

    # ---- arrangements ----------------------------------------------------
    w("## 2. 允许布置、格式与驻留字节额度")
    w("")
    w("| 布置 | 设备 | 存储格式 | 位宽 (B) | 公开舍入规则 | 计划 | 逻辑峰值 (槽) | 字节额度 (B) |")
    w("| --- | --- | --- | ---: | --- | --- | ---: | ---: |")
    for arr in wo.arrangements:
        rec = receipts.get(arr.arr_id)
        fmt = rec["format"] if rec else None
        plan = rec["plan"] if rec else None
        w(
            f"| `{arr.arr_id}` | `{arr.device_id}` | `{arr.format_id}` | "
            f"{fmt['bytes_per_element'] if fmt else get_width(wo, arr.format_id)} | "
            f"{fmt['rounding_rule'] if fmt else ''} | `{arr.plan_id}` | "
            f"{plan['logical_peak_slots'] if plan else '?'} (work {plan['work'] if plan else '?'}) | "
            f"{arr.byte_quota} |"
        )
    w("")
    w("> 两个布置使用同一棵经 `tensorfrontier.validate.require` 复核的二叉收缩树，")
    w("> 因而现有计划回执（`Plan.peak`/`Plan.work`/成本收据）完全相同；差异只在设备格式位宽")
    w("> 与实测回读舍入。字节峰值按库日志的 claim-before-release 事件重建：新结果 claim 时，")
    w("> 尚未 release 的旧中间结果与新结果并存计入；原始输入 20 个元素另列，不计入中间驻留额度。")
    w("")

    # ---- per arrangement results ----------------------------------------
    for ai, arr in enumerate(wo.arrangements, start=1):
        rec = receipts.get(arr.arr_id)
        w(f"## 3.{ai} 布置 `{arr.arr_id}`（设备 `{arr.device_id}` / `{arr.format_id}`）")
        w("")
        if rec is None:
            w("*该布置在截止前没有收到认证回执（查验未完成，按未定处理）。*")
            w("")
            continue
        br = rec["byte_residency"]
        ll = rec["logical_ledger"]
        w(f"**认证状态：`{rec['status']}`** — {rec['reason']}")
        w("")
        w(f"### 3.{ai}.1 驻留字节核算（含释放前并存）")
        w("")
        w(f"- 逻辑临时槽峰值：**{ll['temporary_peak_slots']} slots**"
          f"（日志回放 {ll['replay_peak_slots']}，计划收据 {ll['tree_peak_slots']}，三者一致：`{ll['ledger_consistent']}`）")
        w(f"- 格式位宽：{rec['format']['bytes_per_element']} B/元素 → **实际驻留字节峰值：{br['byte_peak']} B**"
          f"（额度 {br['quota_bytes']} B → `capacity_ok={br['capacity_ok']}`）")
        peak_buffers = ", ".join(
            f"mask {b['node_mask']}：{b['logical_slots']} 槽 × {rec['format']['bytes_per_element']} B = {b['bytes']} B"
            for b in br["peak_coexistence_buffers"]
        )
        w(f"- 峰值并存组成（日志事件 #{br['peak_event_index']}）：{peak_buffers}")
        inp = br["inputs_listed_separately"]
        input_breakdown_text = "; ".join(
            f"#{b['operand_index']} {list(b['axes'])}={b['slots']}槽" for b in inp["breakdown"]
        )
        w(f"- 原始输入另列：{inp['input_slots_total']} 槽 / {inp['input_bytes_in_format']} B"
          f"（{input_breakdown_text}），不计入本额度")
        w("")
        w("完整字节时间线（每个 claim/release 事件后的并存缓冲）：")
        w("")
        w("| # | 事件 | mask | 本次槽 | 日志活槽总数 | 驻留字节 | 并存缓冲 (mask:槽→字节) |")
        w("| ---: | --- | ---: | ---: | ---: | ---: | --- |")
        for ev in br["timeline"]:
            comp = "; ".join(f"{b['node_mask']}:{b['logical_slots']}→{b['bytes']}B" for b in ev["live_buffers"])
            w(f"| {ev['event_index']} | {ev['event']} | {ev['node_mask']} | {ev['charged_slots']} | "
              f"{ev['journal_live_slots_total']} | {ev['resident_bytes_total']} | {comp} |")
        w("")

        w(f"### 3.{ai}.2 实际回读输出与逐坐标误差区间")
        w("")
        w("回读值由回报格式工件的位模式解码得到（每个中间节点先按公开规则舍入、写 `tf-handoff/1`")
        w("JSON、再从磁盘读回解码，下一节点只消费读回值）。区间为公开舍入半径在完整收缩图上做精确")
        w("有理数区间传播得到的严格包络映射出的绝对误差区间；`覆盖` 列断言精确仿真误差落在区间内。")
        w("")
        w("| 坐标 | 精确参照 y* | 实际回读 ŷ（精确） | 根位模式 | 实测绝对误差 e（精确） | "
          "可复核误差区间 [lo, hi]（十进制） | 区间上界≤τ | 覆盖实际误差 |")
        w("| --- | ---: | ---: | --- | ---: | --- | :---: | :---: |")
        for c in rec["coordinate_certificates"]:
            iv = c["certified_error_interval"]
            w(
                f"| {c['coordinate_index']} {_coord_name(c)} | {c['reference_exact']} | "
                f"{_f(c['readback_exact'])} | `{c['root_bits_hex']}` | {_f(c['actual_abs_error_exact'])} "
                f"({c['actual_abs_error_decimal']:.6g}) | "
                f"[{_f(iv['lo'])}, {_f(iv['hi'])}] ({c['certified_interval_decimal'][0]:.6g}–"
                f"{c['certified_interval_decimal'][1]:.6g}) | "
                f"{'是' if c['interval_upper_within_tolerance'] else '否'} (τ={c['absolute_tolerance']:g}) | "
                f"{'是' if c['interval_covers_actual_error'] else '否'} |"
            )
        w("")
        checks = rec["certificate_checks"]
        w("证书自检："
          f"区间覆盖全部实际误差=`{checks['all_intervals_cover_exact_error']}`；"
          f"区间上界全部满足 τ=`{checks['all_interval_uppers_within_tolerance']}`；"
          f"精确误差全部满足 τ=`{checks['all_exact_errors_within_tolerance']}`。")
        if checks["ieee_rounder_struct_crosscheck"]:
            for msg in checks["ieee_rounder_struct_crosscheck"]:
                w(f"- 舍入器交叉核对：{msg}")
        changed = [e for e in rec["rounding_events"] if e["rounding_changed_value"]]
        if changed:
            w("")
            w(f"发生实际舍入改变的存储点（{len(changed)} 个）：")
            w("")
            w("| 节点 mask | 坐标 | 舍入前精确值 | 保存/读回值 | 舍入增量 | 位模式 |")
            w("| ---: | --- | ---: | ---: | ---: | --- |")
            for e in changed:
                w(
                    f"| {e['node_mask']} | {e['coordinate_index']} {e['coordinate']} | "
                    f"{_f(e['pre_round_exact'])} | {_f(e['stored_exact'])} | "
                    f"{_f(e['rounding_delta'])} | `{e['bits_hex']}` |"
                )
        else:
            w("")
            w("所有中间/输出存储点的舍入均未改变数值（精确输入直接参与收缩；该网数值均为")
            w("该格式可精确表示的小整数），故实测回读与精确参照逐坐标相同；上表非退化区间来自")
            w("公开舍入规则的最坏包络传播，而非舍入实际发生。")
        w("")
        w(f"根输出回报工件：`{rec['output_readback_artifact']}`；"
          f"独立回读副本：`{rec.get('output_readback_copy', rec['output_readback_artifact'])}`；"
          f"handoff 文件 {len(rec['handoff_artifacts'])} 个，清单见回执 JSON。")
        w("")

    # ---- adjudication ----------------------------------------------------
    w("## 4. 截止核对与工单裁决")
    w("")
    if verdict.get("cutoff"):
        w(f"- 停止信号：`{verdict['cutoff']['stop_signal_id']}`"
          + (f"（{verdict['cutoff']['note']}）" if verdict["cutoff"].get("note") else ""))
        w(f"- 截止时已收到的终端认证回执：{verdict['receipts_received']}")
    else:
        w(f"- 已收到的终端认证回执：{verdict['receipts_received']}")
    if verdict["receipts_pending"]:
        w(f"- 无终端回执/查验未完成的布置（不计为失败，列为未定）：{verdict['receipts_pending']}")
    w("")
    w(f"### 裁决：**{verdict['verdict_zh']}（`{verdict['verdict']}`）**")
    w("")
    w(f"> {verdict['decision_basis']}")
    w("")
    if verdict.get("deliverable_arrangements"):
        w("**交付布置：**")
        for arr_id in verdict["deliverable_arrangements"]:
            rec = receipts[arr_id]
            vals = ", ".join(
                f"c{c['coordinate_index']}={_f(c['readback_exact'])}" for c in rec["coordinate_certificates"]
            )
            w(f"- `{arr_id}`（{rec['device_id']} / {rec['format']['format_id']}，"
              f"字节峰值 {rec['byte_residency']['byte_peak']} B ≤ 额度 {rec['byte_residency']['quota_bytes']} B）"
              f"；回读输出（轴序 {rec['reference']['output_axes']}）：{vals}")
    w("")
    w("## 5. 复跑方式")
    w("")
    w("```sh")
    w("cd /workspace")
    w(f"python3 -m workorder.cli run --spec {spec_path} --out {out_dir}")
    w("python3 -m workorder.cli selftest")
    w("```")
    w("")
    w("机器可读产物：`receipts/<arr>.json`（完整回执）、`verdict.json`（裁决）、")
    w("`handoff/<arr>/*.json`（回报格式保存/读回工件）、`readback/`。")
    w("")
    return "\n".join(lines)


def get_width(wo, format_id: str) -> int:
    from .formats import get_format

    return get_format(format_id).bytes_per_element


def write_report(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
