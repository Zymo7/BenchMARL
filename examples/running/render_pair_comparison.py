"""Render recorded positions from evaluate_pair_navigation.py with Pillow and FFmpeg."""

import argparse
import json
import math
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

W, H = 1560, 800
BG = "#0a1423"
INK = "#edf4fa"
MUTED = "#a1b6cf"
COLORS = ["#52dfce", "#ffb357"]
NAMES = {
    "open": "开放交叉",
    "gate": "窄口会车",
    "history": "历史配对",
    "blocked": "受阻恢复",
}
LABELS = {
    "T0": "T0 · 从零训练",
    "warm_slow": "示范初始化 · 慢速微调",
    "warm_jitter_slow": "示范 · 慢速微调 · 随机初态",
    **{f"adaptive{i}": f"自适应 HAN · 种子 {i}" for i in range(3)},
    "lambda_0.95": "HAN · λ = 0.95",
    "lambda_0.9": "HAN · λ = 0.90",
    "lambda_0.8": "HAN · λ = 0.80",
    "r0": "R0 · 原始奖励",
    "r1": "R1 · 安全距离调整",
    "r4": "R4 · 完整奖励",
    "r4_start": "R4 · 起点",
    "r4_long": "R4 · 续训",
    "r5_long": "R5 · 目标收敛",
    "mlp": "MLP",
    "gru": "GRU",
    "han": "HAN",
    "freeze_peer": "HAN · 相遇后冻结",
    "clear_peer": "HAN · 相遇后清空",
    "freeze0": "HAN · 全程冻结",
    "freeze4": "HAN · 第 4 步后冻结",
    "clear4": "HAN · 第 4 步清空",
}


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2
    )


def representative(data, models):
    rows = data["results"]
    patterns = [
        tuple(rows[m][i]["metrics"]["safe"] for m in models)
        for i in range(data["count"])
    ]
    common = Counter(patterns).most_common(1)[0][0]
    typical = [median(r["metrics"]["steps"] for r in rows[m]) for m in models]
    return min(
        (i for i, p in enumerate(patterns) if p == common),
        key=lambda i: sum(
            abs(rows[m][i]["metrics"]["steps"] - t) for m, t in zip(models, typical)
        ),
    )


def frame(data, models, index, t, end):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size, color=INK, bold=False):
        d.text((x, y), s, font=font(size, bold), fill=color, anchor="lm")

    layout = data["layout"]
    budgets = [
        int(
            Path(
                data["checkpoints"][
                    "han" if m.startswith(("freeze", "clear", "lambda_")) else m
                ]
            ).stem.split("_")[-1]
        )
        for m in models
    ]
    mixed = len(set(budgets)) > 1
    title = "同一检查点分支续训" if mixed else f"训练 {budgets[0]:,} 帧"
    text(36, 45, NAMES[layout] + "   /   双智能体 IPPO", 34, bold=True)
    text(
        38,
        94,
        f"{title}     ·     留出初态 #{index:02d}     ·     确定性策略     ·     2 倍速",
        21,
        MUTED,
    )
    text(1260, 52, f"{t:03d}  /  {end:03d} 步", 28, bold=True)
    for j, m in enumerate(models):
        row = data["results"][m][index]
        metrics = row["metrics"]
        x = 28 + j * 508
        y = 402
        d.rounded_rectangle(
            (x, 132, x + 488, 694), 20, fill="#112338", outline="#243b54", width=2
        )
        text(
            x + 20,
            170,
            "HAN · λ = 1.00" if m == "han" and "retentions" in data else LABELS[m],
            28,
            bold=True,
        )
        if mixed:
            text(x + 330, 170, f"{budgets[j]:,} 帧", 21, MUTED)

        def xy(pt):
            return (round(x + 244 + pt[0] * 134), round(y - pt[1] * 134))

        def circle(pt, r, fill=None, outline=None, width=1):
            a, b = xy(pt)
            d.ellipse(
                (a - r, b - r, a + r, b + r), fill=fill, outline=outline, width=width
            )

        for a in range(-3, 4):
            for b in range(-3, 4):
                circle((a / 2, b / 2), 1, "#38506b")
        if layout != "open":
            for side in [-1, 1]:
                # Crop the circular walls at the viewport edges.
                for pixel in range(-114, 115):
                    h = round(134 * 1.01 - max(0, (134 * 0.85) ** 2 - pixel**2) ** 0.5)
                    d.line(
                        (
                            x + 244 + pixel,
                            y + side * h,
                            x + 244 + pixel,
                            y + side * 196,
                        ),
                        fill="#354960",
                    )
        for i, color in enumerate(COLORS):
            circle(row["goals"][i], 14, outline=color, width=2)
            circle(row["goals"][i], 3, color)
            track = [xy(p[i]) for p in row["positions"][: t + 1]]
            if len(track) > 1:
                d.line(track, fill=("#278c8c", "#b67538")[i], width=3)
            point = row["positions"][min(t, metrics["steps"])][i]
            if 0 < t <= metrics["steps"] and row["contacts"][t - 1][i]:
                circle(point, 18, outline="#ff627c", width=3)
            circle(point, 13, color, INK, 1)
        if "retention" in row and t >= 4 and row["retention"]:
            pair = row["retention"][min(t // 4, len(row["retention"])) - 1]
            for i, value in enumerate(pair):
                text(x + 260 + 110 * i, 625, f"λ {value:.3f}", 19, COLORS[i], True)
        hit = any(any(c) for c in row["contacts"][:t])
        status = "发生碰撞" if hit else "通行中"
        if t >= metrics["steps"]:
            status = "安全到达" if metrics["safe"] else ("碰撞" if hit else "超时")
            if hit and metrics["timeout"]:
                status = "碰撞并超时"
            status += f"  ·  {metrics['steps']} 步"
        if layout == "open":
            distance = max(
                min(
                    math.dist(pt[i], row["goals"][i])
                    for pt in row["positions"][: t + 1]
                )
                for i in range(2)
            )
            text(x + 266, 624, f"最差最近距离  {distance:.4f}", 18, MUTED)
        text(x + 18, 624, status, 20, "#ff8696" if hit else INK, True)
        text(
            x + 18,
            665,
            f"团队安全成功    {data['summary'][m]['safe']} / {data['count']}",
            20,
            MUTED,
        )
    text(36, 737, "实心圆为智能体，空心圆为对应目标。红圈标记接触。", 21, MUTED)
    if layout == "open":
        text(
            720,
            737,
            "取两台各自最小目标距离中的较大值，低于 0.1000 即全员到达。",
            20,
            INK,
        )
    if layout == "history":
        who = "青色" if data["results"][models[0]][index]["priority"] == 0 else "橙色"
        text(920, 737, f"指定{who}先行    ·    第 4 至 11 步遮挡动态观测", 20, INK)
    d.rectangle((36, 775, 1524, 779), fill="#293e55")
    d.rectangle((36, 775, 36 + 1488 * t / end, 779), fill=COLORS[0])
    return im


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs=3, default=["mlp", "gru", "han"])
    p.add_argument("--index", type=int)
    args = p.parse_args()
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "20",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for path in args.files:
            data = json.loads(path.read_text())
            i = representative(data, args.models) if args.index is None else args.index
            print(path, i)
            end = max(data["results"][m][i]["metrics"]["steps"] for m in args.models)
            for t in range(end + 1):
                pixels = frame(data, args.models, i, t, end).tobytes()
                proc.stdin.write(pixels * (14 if t == 0 else 38 if t == end else 1))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
