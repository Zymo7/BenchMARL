"""Reproducible comparison table and selected effect estimates for the narrative."""

import json

import numpy as np

from .decision import metric
from .offline import LOCK, NAMES
from .summary import read_table, save
from .verify import ROOT


def compact():
    config = json.loads(LOCK.read_text())
    selected = config["selected"]
    mae = read_table("offline_mae")
    paired = read_table("paired")
    stats = read_table("write_stats")
    lead = read_table("offline_lead")
    estimates = read_table("lead_ci")
    rows = []

    def pick(data, a, **kw):
        return next(
            r for r in data if r["arm"] == a and all(r[k] == v for k, v in kw.items())
        )

    def avg(data, a, key, **kw):
        return np.mean(
            [
                float(r[key])
                for r in data
                if r["arm"] == a and all(r[k] == v for k, v in kw.items())
            ]
        )

    def base_gain(a, scene="6", ref="E0"):
        return pick(paired, a, scene=scene, reference=ref)

    for a in NAMES:
        r = base_gain(a)
        lead_result = pick(estimates, a, scene="6")
        q = base_gain(a, ref="R0")
        rows.append(
            dict(
                arm=a,
                cal=100 * (1 - config["cal_mae"][a] / config["cal_mae"]["E0"]),
                mae=float(r["mae"]),
                gain=float(r["gain"]),
                lo=float(r["lo"]),
                hi=float(r["hi"]),
                gain_R0=float(q["gain"]),
                lo_R0=float(q["lo"]),
                hi_R0=float(q["hi"]),
                normal=float(base_gain(a, "4")["gain"]),
                transfer=float(base_gain(a, "7")["gain"]),
                lead_ms=float(lead_result["lead_ms"]),
                diff_ms=float(lead_result["diff_ms"]),
                lead_lo=float(lead_result["lo"]),
                lead_hi=float(lead_result["hi"]),
                fp_pct=avg(lead, a, "fpr_pct", split="test", scene="6"),
                **{
                    w: metric(mae, a, w)
                    for w in ("pre", "early5", "next10", "late", "full")
                },
                **{f"h{h}": metric(mae, a, h=h) for h in (1, 5)},
                **{
                    k: avg(stats, a, k, split="test", scene="6", window="primary")
                    if a not in NAMES[:5]
                    else ""
                    for k in (
                        "open_pct",
                        "abs_e",
                        "abs_eta",
                        "W_norm",
                        "eff_rank",
                        "cos31",
                    )
                },
            )
        )
    save("overview", rows)
    text = [
        "# 第18轮附表　校准选择与确认结果",
        "",
        "主窗为交叉反向后第 0 至 14 步，当前距动障表面不超过 0.40。除提前量和误报率外，表内百分数均为相对 E0 的三步间隙平均绝对误差降低，正数较好。每个分组对三个种子等权。粗体标出由校准集锁定的主候选。",
        "",
        "|规则|校准 %|确认 % [95% 区间]|无事件 %|集群反向 %|提前量差 ms|实际误报 %|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        a = r["arm"].replace("_", "·")
        if r["arm"] == selected["best"]:
            a = "**" + a + "**"
        text.append(
            f"|{a}|{r['cal']:+.2f}|{r['gain']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['normal']:+.2f}|{r['transfer']:+.2f}|{r['diff_ms']:+.2f}|{r['fp_pct']:.2f}|"
        )
    text.extend(
        [
            "",
            "R0 同时代表 T1、D1、M1。T2·50/90 为误差分位数，T7·5 为半衰期 5 步。M0、M4 的后缀分别为固定步长与上限。D0·pure 完全去掉误差幅度调制。E1 为第16轮使用 Lag3 的关联记忆预测器。E0–E4 原权重直接评测，未参加新规则选择。",
            "",
            "完整数据见 [汇总表](overview.csv)、[逐种子逐窗口](offline_mae.csv)、[配对统计](paired.csv)、[误报与提前量](offline_lead.csv) 和 [写入统计](write_stats.csv)。",
        ]
    )
    (ROOT / "tables" / "对照表.md").write_text("\n".join(text) + "\n")
    print(selected)
    for a in dict.fromkeys(
        [selected["best"], "R0", "D0", "D5", "D8", "M3", "M7", "E2", "C_abc"]
    ):
        print(a, pick(rows, a))
    print(
        "oracle seed0 only",
        metric(mae, "oracle"),
        pick(lead, "oracle", split="test", scene="6"),
    )


if __name__ == "__main__":
    compact()
