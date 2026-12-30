"""Build numerical sections only from verified paired tables."""

from .maps import ROOT, GROUPS
from .summary import TABLE, LABEL, SUBSETS, read


def build():
    data = {
        (r["group"], r["scene"], r["seed"]): r for r in read(TABLE / "outcomes.csv")
    }
    paired = {
        (r["before"], r["after"], r["scene"]): r for r in read(TABLE / "paired.csv")
    }
    move = {(r["before"], r["scene"]): r for r in read(TABLE / "motion.csv")}
    inter = {
        (r["before"], r["after"], r["metric"]): r
        for r in read(TABLE / "interaction.csv")
    }
    val = read(TABLE / "validation.csv")
    lines = []

    def table(head, rows):
        lines.append("")
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|---|" + "---:|" * (len(head) - 1))
        for row in rows:
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    def score(g, sc, seed="all"):
        r = data[g, sc, str(seed)]
        return " / ".join(f"{float(r[k]):.2f}" for k in ("safe", "hit"))

    def ci(r, prefix=""):
        return f"{float(r[prefix + 'pp']):+.2f} [{float(r[prefix + 'lo']):+.2f}, {float(r[prefix + 'hi']):+.2f}]".replace(
            "-0.00", "0.00"
        )

    lines.append(
        "## 六类测试结果\n\n每格为全队安全到达率 / 碰撞率，单位为 %。各类 768 回合，均为训练和验证之外的地图。"
    )
    table(
        ["测试场景", "P3 静态", "Lag3 每步", "Lag3 四步 + D"],
        [[label, *[score(g, sc) for g in GROUPS]] for sc, label in zip(SUBSETS, LABEL)],
    )
    lines.append(
        "![六类测试](figures/六类测试.png)\n\n## 从静止到运动\n\n差值为同图小圆动起来后减去静止时的成绩，单位为百分点。成功率变化越接近零，损失越小。方括号是按地图编号聚类的 95% 配对区间。"
    )
    table(
        ["模型", "交叉成功率差", "迁移成功率差", "两类成功率差", "两类碰撞率差"],
        [
            [
                g,
                *[
                    ci(move[g, s], "safe_")
                    for s in ("cross_fixed", "swarm_fixed", "fixed")
                ],
                ci(move[g, "fixed"], "hit_"),
            ]
            for g in GROUPS
        ],
    )
    lines.append(
        "动障两类共 1,536 回合。各类接触可重复，第一列碰撞计数按团队每回合最多一次。"
    )
    table(
        [
            "模型",
            "总碰撞",
            "触及动障",
            "触及静障",
            "同伴相撞",
            "实际重叠",
            "无碰撞超时",
        ],
        [
            [
                g,
                *[
                    data[g, "moving", "all"][k + "_n"]
                    for k in ("hit", "small", "large", "peer", "overlap", "timeout")
                ],
            ]
            for g in GROUPS
        ],
    )
    lines.append(
        "## 同图、同种子的策略差异\n\n下表前两列数值是动障两类上候选减参照。最后一列衡量候选相对参照的成功率优势在障碍动起来后增加了多少，正值表示泛化损失较小。"
    )
    pairs = [
        ("R00", "Lag3"),
        ("R00", "Lag3D4"),
        ("Lag3", "Lag3D4"),
        ("prefix", "Lag3"),
        ("prefix", "Lag3D4"),
        ("zeroD", "Lag3D4"),
    ]
    table(
        [
            "候选 − 参照",
            "动障成功率差",
            "动障碰撞率差",
            "动障接触率差",
            "成功率变化之差",
        ],
        [
            [
                b + " − " + a,
                *[
                    ci(paired[a, b, "moving"], k + "_")
                    for k in ("safe", "hit", "small")
                ],
                ci(inter[a, b, "safe"]),
            ]
            for a, b in pairs
        ],
    )
    lines.append(
        "prefix 是两个 HAN 共同冻结的第 512 批 P3。网络输出层只有加性修正，关读后与该起点相同。zeroD 是四步版训练完成后仅在推理时把 D 置零，保留其他参数。"
    )
    table(
        ["动障两类", "种子 0", "种子 1", "种子 2", "三种子合并"],
        [
            [g, *[score(g, "moving", seed) for seed in (0, 1, 2, "all")]]
            for g in (*GROUPS, "prefix", "zeroD")
        ],
    )
    table(
        ["候选 − 参照", "碰撞变成功", "成功变碰撞", "消除动障接触", "新增动障接触"],
        [
            [
                b + " − " + a,
                *[
                    paired[a, b, "moving"][k]
                    for k in (
                        "hit_to_safe",
                        "safe_to_hit",
                        "small_removed",
                        "small_added",
                    )
                ],
            ]
            for a, b in pairs
        ],
    )
    lines.append(
        "## 训练过程\n\n静态验证每次共 128 回合。训练期间按原步末计分监测趋势，正式评估统一使用原生 VMAS 子步计分。仅使用末版，不按验证或测试成绩挑选种子。"
    )
    table(
        ["模型", "批次", "三种子平均成功率", "三种子平均碰撞率"],
        [
            [
                g,
                t,
                *[
                    f"{sum(float(r[k]) for r in val if r['group'] == g and int(r['batch']) == t) / 3:.2f}%"
                    for k in ("safe", "hit")
                ],
            ]
            for g in GROUPS
            for t in ((32, 256, 512, 733) if g == "R00" else (544, 640, 733))
        ],
    )
    lines.append("![静态验证](figures/静态验证.png)\n")
    (ROOT / "数据对照.md").write_text("# 第 15 轮 · 数据对照\n\n" + "\n".join(lines))


if __name__ == "__main__":
    build()
