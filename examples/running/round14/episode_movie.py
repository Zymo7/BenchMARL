"""Draw a synchronized, discrete-step VMAS replay. No interpolation or resimulation."""

import csv
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor

OUT = (
    Path(__file__).resolve().parents[2]
    / "outputs/HAN研究/14_避障与避碰/回放_HC1_运动图52"
)
BG = "#ECF1F5"
WHITE = "#FFFFFF"
INK = "#132E43"
MUTED = "#516B7C"
GRID = "#DAE5EC"
ACCENT = "#CE5C16"
RED = "#C82E4C"
TEAL = "#007765"
COLORS = ["#2467B5", "#008375", ACCENT, "#805BB3"]
Z = 2
FPS = 30
W, H = 1920, 1080
ORIGIN = np.array([456, 552])
SCALE = 240
ANGLE = 2 * np.pi / 32


@lru_cache(None)
def font(size, style):
    if style == "num":
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size * Z
        )
    name = "Bold" if style == "bold" else "Regular"
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + name + ".ttc", size * Z, index=2
    )


def mix(a, b, w):
    return tuple(
        round(x * (1 - w) + w * y)
        for x, y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b))
    )


def point(p):
    return tuple(round(z * Z) for z in p)


def xy(p):
    return ORIGIN + np.array([1, -1]) * SCALE * p


def label(d, x, y, text, size, color=INK, style="reg", align="l"):
    f = font(size, style)
    box = f.getbbox(text, anchor=align + "m")
    d.text(
        (int(x * Z), int(y * Z - (box[1] + box[3]) / 2)),
        text,
        font=f,
        fill=color,
        anchor=align + "m",
    )


def rect(d, x, y, u, v, color, r=0, outline=None):
    d.rounded_rectangle(
        (point((x, y)), point((u, v))),
        radius=r * Z,
        fill=color,
        outline=outline,
        width=Z,
    )


def line(d, pts, color, width=1):
    d.line([point(p) for p in pts], fill=color, width=round(width * Z), joint="curve")


def dot(d, p, r, color, outline=None, w=1):
    x, y = p
    d.ellipse(
        (point((x - r, y - r)), point((x + r, y + r))),
        fill=color,
        outline=outline,
        width=round(w * Z),
    )


def arrow(d, p, vec, c, size=7):
    vec = np.asarray(vec)
    if np.linalg.norm(vec) < 0.01:
        return
    direct = vec / np.linalg.norm(vec)
    transverse = np.array([-direct[1], direct[0]])
    tip = p + vec
    line(d, [p, tip - size * direct * 0.7], c, 2.5)
    d.polygon(
        [
            point(q)
            for q in (
                tip,
                tip - size * direct + size * 0.48 * transverse,
                tip - size * direct - size * 0.48 * transverse,
            )
        ],
        fill=c,
    )


def captions(t):
    if t == 0:
        return "四个独立目标", "同色空心圆是目标。灰色为静障，红色动障沿虚线往返。"
    if t <= 13:
        return "记忆开始更新", "A3 在第 2 步首次写入。风险门尚未打开，动作修正为零。"
    if t <= 19:
        return (
            "第一次改变动作",
            "A1 和 A4 从第 14 步开始修正动作，A3 和 A2 分别从第 15、17 步开始。",
        )
    if t <= 27:
        return (
            "早期动作开始积累",
            "A1 与 A3 的小幅修正改变了后续位置，两者将影响第 46 步的间隙。",
        )
    if t <= 31:
        return "A3 的纵向修正", "第 29 步的修正量为 0.00681，是 A3 会车前的峰值。"
    if t <= 35:
        return (
            "轨迹逐渐分开",
            "对照组全程关闭读出。到第 35 步，A3 的两条轨迹相差 0.00168。",
        )
    if t <= 38:
        return (
            "第 36 步  /  静障边缘",
            "A3 第 19 束雷达在两条轨迹上分别未命中和命中静障，纵向指令明显分开。",
        )
    if t <= 40:
        return (
            "第 39 步  /  A1 的轨迹影响到 A3",
            "只关闭 A1 的读出，A3 的雷达回波从这一步开始出现差异。",
        )
    if t <= 43:
        return (
            "第 41 步  /  A1 改变了 A3 的观测",
            "只关闭 A1 时，A3 的第 24 束雷达会扫到 A1。两条轨迹的横向指令相差 0.103。",
        )
    if t <= 45:
        return (
            "第 44 步  /  接近动障",
            "A3 在开读和全程关读两条轨迹上的位置差达到 0.01658。",
        )
    if t == 46:
        return (
            "第 46 步  /  步末判定不同",
            "开读时步末间隙大于阈值，关读时低于阈值。接下来放大查看物理子步。",
        )
    if t <= 51:
        return (
            "接触后分离",
            "A3 的快权重净变化在第 47 步达到峰值。两条轨迹都发生了物理接触。",
        )
    if t <= 68:
        return (
            "绕行动障",
            "红色动障向右移动，A3 暂时远离左侧目标。曲线仍显示各自的独立记忆。",
        )
    if t <= 80:
        return (
            "第 72 步  /  A1 的动作峰值",
            "A1 的修正量达到 0.01681。动作峰值与最大权重出现的时刻不同。",
        )
    if t < 94:
        return (
            "陆续抵达",
            "A2、A4 和 A1 依次在第 87、89、93 步到达，各自停驻并停止控制。",
        )
    if t < 111:
        return "A3 继续前往目标", "其余三个智能体已经到达。A3 从静态障碍的上方绕行。"
    if t < 123:
        return (
            "第 114 步  /  A3 的动作峰值",
            "A3 全程最大的动作修正为 0.01286，发生在绕行后半程。",
        )
    if t < 148:
        return "最后一段", "A3 逐渐接近左侧目标，风险门关闭时即便记忆非零，修正也为零。"
    return (
        "第 148 步  /  全员到达",
        "快权重改变了轨迹与步末判定，但开读、关读都发生过物理接触。",
    )


def timeline(t):
    if t == 0:
        return 48, "起点"
    if t == 148:
        return 84, "结束"
    if t == 46:
        return 108, "定格"
    if t in (36, 41):
        return 54, "定格"
    if 14 <= t <= 51:
        return 15, "0.2×"
    return 6, "0.5×"


def grid_xy(t, y, value, top, cap):
    return (t + value / 148 * 290, top + 77 - y / cap * 73)


def base(dta):
    im = Image.new("RGB", (W * Z, H * Z), BG)
    d = ImageDraw.Draw(im)
    rect(d, 0, 0, W, 110, INK)
    label(d, 52, 54, "多智能体导航", 42, WHITE, "bold")
    line(d, [(355, 31), (355, 79)], "#527084", 2)
    label(d, 387, 54, "HAN 快权重回放", 31, "#D0E6F1", "bold")
    label(d, 742, 55, "HC1   /   种子 1   /   运动图 52", 23, "#BFD2DF")
    rect(d, 34, 132, 878, 1047, WHITE, 22)
    rect(d, 60, 156, 852, 948, "#F7FAFC", 7, GRID)
    for a in np.arange(-1.5, 1.51, 0.25):
        c = "#DCE6ED" if abs(a) < 1e-6 else "#EAF0F4"
        line(d, [xy([a, -1.65]), xy([a, 1.65])], c, 1)
        line(d, [xy([-1.65, a]), xy([1.65, a])], c, 1)
    for x in range(-140, 142, 16):
        line(d, [(456 + x, 552), (456 + x + 7, 552)], "#E38D9D", 2.3)
    for p in dta["fixed"]:
        v = xy(p)
        dot(d, v, 36, "#ADBECB", "#7991A2", 1.5)
        for h in [-18, -6, 6, 18]:
            a = np.sqrt((30 * 30 - h * h) / 2)
            line(
                d,
                [
                    v + [h * 0.707 - a, h * 0.707 + a],
                    v + [h * 0.707 + a, h * 0.707 - a],
                ],
                "#C4D0DA",
                2,
            )
    for i, c in enumerate(COLORS):
        p = xy(dta["goals"][i])
        dot(d, p, 24, mix(c, WHITE, 0.92), c, 2.4)
        dot(d, p, 15, None, c, 1.5)
        label(d, *p, str(i + 1), 16, c, "bold", "m")
    for x, c, name in [
        (87, COLORS[0], "智能体"),
        (277, COLORS[0], "同色目标"),
        (495, "#98ADBD", "静态障碍"),
        (697, RED, "运动障碍"),
    ]:
        dot(d, (x, 997), 12, c if x != 277 else WHITE, c, 2.4)
        if x == 277:
            dot(d, (x, 997), 6, None, c, 1.6)
        label(d, x + 24, 997, name, 22, MUTED)
    rect(d, 901, 132, 1886, 760, WHITE, 22)
    label(d, 933, 176, "四个智能体的独立记忆", 30, INK, "bold")
    label(d, 1850, 177, "浅色为全程曲线，深色为已走过的部分", 20, MUTED, "reg", "r")
    label(d, 1053, 233, "快权重矩阵", 20, MUTED, "bold", "m")
    label(d, 1318, 233, "权重大小   /   0 – 2.4", 21, MUTED, "bold", "m")
    label(d, 1693, 233, "动作修正   /   0 – 0.02", 21, MUTED, "bold", "m")
    for i, c in enumerate(COLORS):
        y = 260 + 110 * i
        if i == 2:
            rect(d, 918, y - 4, 1864, y + 103, "#FFFAF3", 10)
        label(d, 941, y + 54, "A" + str(i + 1), 30, c, "bold", "m")
        end = int(dta["arrived"][:, i].argmax() + 1)
        for x, k, cap in [(1154, "norm", 2.4), (1547, "du", 0.02)]:
            top = y + 16
            for tick in [0, 46, 100, 148]:
                u = x + tick / 148 * 290
                line(
                    d,
                    [(u, top + 2), (u, top + 78)],
                    "#F1C7AE" if tick == 46 else "#E6ECF1",
                    1.5,
                )
                if i == 3:
                    label(
                        d,
                        u,
                        715,
                        str(tick),
                        17,
                        ACCENT if tick == 46 else MUTED,
                        "num",
                        "m",
                    )
            line(d, [(x, top + 77), (x + 290, top + 77)], GRID, 1.5)
            line(
                d,
                [grid_xy(x, 0, 0, top, cap)]
                + [
                    grid_xy(x, v, z, top, cap) for z, v in enumerate(dta[k][:end, i], 1)
                ],
                mix(c, WHITE, 0.76),
                2.3,
            )
    label(d, 933, 719, "负", 17, MUTED)
    for k in range(80):
        rect(
            d,
            970 + k,
            713,
            971 + k,
            724,
            mix("#225AAB", WHITE, k / 40)
            if k < 40
            else mix(WHITE, "#C22F44", (k - 40) / 40),
        )
    label(d, 1060, 719, "正", 17, MUTED)
    rect(d, 901, 782, 1886, 1047, WHITE, 22)
    return im


@lru_cache(None)
def substeps():
    with (OUT / "A3物理子步.csv").open(encoding="utf-8-sig") as f:
        return {
            (int(r["step"]), int(r["substep"]), r["mode"]): r for r in csv.DictReader(f)
        }


def sub_caption(t, j):
    if j == 0:
        return (
            f"第 {t} 步  /  动障位置已更新",
            "动障先移动，A3 还在上一步的位置。两种策略的圆盘都发生了重叠。",
        )
    if j == 5:
        return (
            f"第 {t} 步末  /  间隙恢复为正",
            "原评测只在步末采样，漏掉了刚才发生的接触。",
        )
    if t == 47:
        return (
            "第 47 步  /  接触力改变运动",
            "A3 在第 1 个子步的水平速度由 −0.128 变为 +0.213，快权重动作修正仅 0.00029。",
        )
    return (
        "第 48 步  /  再次发生接触",
        "开读组前两个子步都有接触力。A3 的后退同时受物理碰撞影响。",
    )


def sub_zoom(d, t, j):
    r = substeps()[t, j, "on"]
    rect(d, 45, 147, 865, 1034, WHITE, 16)
    rect(d, 60, 156, 852, 948, "#F7FAFC", 8, GRID)
    label(d, 91, 210, "局部放大   /   全员开读", 30, INK, "bold")
    label(
        d,
        817,
        210,
        ("动障刚更新" if j == 0 else f"物理子步   {j} / 5"),
        26,
        MUTED,
        "bold",
        "r",
    )
    label(d, 92, 266, "每步 0.1 秒，包含 5 个 0.02 秒的积分子步", 22, MUTED)
    scale = 1340

    def to_xy(name):
        return np.array([456, 550]) + scale * np.array(
            [float(r[name + "_x"]) + 0.033, -float(r[name + "_y"]) - 0.020]
        )

    a = to_xy("agent")
    b = to_xy("blocker")
    for i in range(-5, 6):
        line(d, [(456 + i * 67, 318), (456 + i * 67, 782)], "#E4EBF0", 1)
    for i in range(-3, 4):
        line(d, [(80, 550 + i * 67), (832, 550 + i * 67)], "#E4EBF0", 1)
    dot(d, b, 0.09 * scale, mix(RED, WHITE, 0.81), RED, 4)
    dot(d, a, 0.10 * scale, mix(ACCENT, WHITE, 0.81), ACCENT, 4)
    gap = float(r["gap"])
    if gap < 0:
        direction = (a - b) / np.linalg.norm(a - b)
        normal = np.array([-direction[1], direction[0]])
        hull = []
        for center, radius, vec, other_radius in [
            (a, 0.1, -direction, 0.09),
            (b, 0.09, direction, 0.1),
        ]:
            span = gap + 0.19
            theta = np.arccos(
                (span**2 + radius**2 - other_radius**2) / (2 * span * radius)
            )
            for ang in np.linspace(-theta, theta, 65):
                hull.append(
                    point(
                        center
                        + radius * scale * (np.cos(ang) * vec + np.sin(ang) * normal)
                    )
                )
            normal = -normal
        d.polygon(hull, fill=RED)
    dot(d, b, 0.09 * scale, None, RED, 3)
    dot(d, a, 0.10 * scale, None, ACCENT, 3)
    label(d, *a, "A3", 35, ACCENT, "bold", "m")
    label(d, *b, "动障", 31, RED, "bold", "m")
    desc = "圆盘重叠" if gap < 0 else "圆盘已分开"
    label(
        d,
        456,
        823,
        desc + "    " + f"{gap:+.5f}",
        31,
        RED if gap < 0 else TEAL,
        "bold",
        "m",
    )
    label(
        d, 456, 892, "A3 水平速度    " + f"{float(r['vx']):+.3f}", 24, INK, "bold", "m"
    )
    label(
        d,
        456,
        995,
        "局部图按实际半径等比例放大，深红色区域表示重叠",
        22,
        MUTED,
        "reg",
        "m",
    )


def sequence():
    for t in range(149):
        if t in (47, 48):
            for j, n in enumerate(
                (60, 36, 15, 15, 15, 42) if t == 47 else (36, 21, 12, 9, 9, 42)
            ):
                yield t, j, n
        else:
            yield t, None, timeline(t)[0]


def frame(dta, t, canvas, j=None):
    im = canvas.copy()
    d = ImageDraw.Draw(im)
    steps = timeline(t)[1] if j is None else "子步"
    sim_time = t / 10 if j is None else (t - 1) / 10 + j * 0.02
    label(d, 1192, 54, f"第 {t:03d} / 148 步", 27, WHITE, "bold")
    label(d, 1476, 54, f"仿真 {sim_time:05.2f} 秒", 26, WHITE)
    rect(d, 1728, 27, 1866, 82, "#325167", 13)
    label(d, 1797, 54, steps, 24, WHITE, "bold", "m")
    line(d, [(0, 109), (W * t / 148, 109)], "#55CDC0", 5)
    p = dta["p"][t - 1] if t else dta["start"]
    b = dta["blocker"][t - 1] if t else dta["block0"]
    for i, c in enumerate(COLORS):
        pts = [xy(dta["start"][i])] + [xy(a) for a in dta["p"][:t, i]]
        if t:
            line(d, pts, mix(c, WHITE, 0.60), 3.3)
            line(d, pts[-13:], mix(c, WHITE, 0.18), 3.8)
        dot(d, pts[0], 4.3, c)
    if t in (36, 41):
        beam, entity = (18, dta["fixed"][1]) if t == 36 else (23, dta["p"][t - 2, 0])
        # Current observation originates at the pre-action position.
        origin = xy(dta["p"][t - 2, 2])
        direction = np.array([np.cos(beam * ANGLE), -np.sin(beam * ANGLE)])
        ray = np.linalg.norm(xy(entity) - origin) + 38
        for offset in np.arange(0, ray, 11):
            line(
                d,
                [origin + offset * direction, origin + (offset + 6) * direction],
                "#9B561F",
                2.3,
            )
        dot(d, origin, 4, ACCENT)
    dot(d, xy(b), 21.6, RED, "#96273F", 1.8)
    if t and t < 148:
        direction = dta["blocker"][t, 0] - b[0]
        arrow(
            d,
            xy(b) - [10 * np.sign(direction), 0],
            np.array([20 * np.sign(direction), 0]),
            WHITE,
            8,
        )
    for i, c in enumerate(COLORS):
        center = xy(p[i])
        arrived = t and dta["arrived"][t - 1, i]
        if not arrived and t:
            vel = dta["v"][t - 1, i] * [1, -1]
            if np.linalg.norm(vel) > 0.05:
                arrow(d, center, vel / np.linalg.norm(vel) * 37, c, 10)
        dot(d, center, 24, c, "#FFFFFF", 1.6)
        label(d, *center, str(i + 1), 24, WHITE, "bold", "m")
        if arrived:
            dot(d, center, 28, None, c, 2)
        y = 260 + i * 110
        E = dta["E"][t - 1, i] if t else np.zeros((16, 8))
        # Fixed diverging scale for all agents and steps.
        arr = np.clip(E / 0.67, -1, 1)[:, :, None]
        rgb = np.where(arr > 0, np.array([194, 47, 68]), np.array([34, 90, 171]))
        colors = np.uint8((1 - abs(arr)) * np.array([238, 243, 247]) + abs(arr) * rgb)
        chip = Image.fromarray(colors).resize(
            (96 * Z, 88 * Z), Image.Resampling.NEAREST
        )
        im.paste(chip, point((1005, y + 6)))
        for x, k, cap, n in [(1154, "norm", 2.4, 3), (1547, "du", 0.02, 5)]:
            top = y + 16
            cur = x + 290 * t / 148
            line(d, [(cur, top + 1), (cur, top + 78)], MUTED, 1.1)
            end = int(dta["arrived"][:, i].argmax() + 1)
            vals = dta[k][: min(t, end), i]
            pts = [grid_xy(x, 0, 0, top, cap)] + [
                grid_xy(x, val, num, top, cap) for num, val in enumerate(vals, 1)
            ]
            if t:
                line(d, pts, c, 2.8)
            if t <= end:
                dot(d, pts[-1], 5, c, WHITE, 1)
            value = vals[-1] if t else 0
            txt = "已停驻" if t > end else f"{value:.{n}f}"
            label(
                d,
                x + 291,
                y + 7,
                txt,
                19,
                c if t <= end else MUTED,
                "bold" if t > end else "num",
                "r",
            )
    if j is not None:
        sub_zoom(d, t, j)
    title, sub = captions(t) if j is None else sub_caption(t, j)
    label(d, 935, 831, title, 29, INK, "bold")
    label(d, 935, 884, sub, 22, MUTED)
    line(d, [(935, 918), (1852, 918)], GRID, 1.3)
    label(d, 935, 956, "A3 与动障的表面间隙", 23, INK, "bold")
    label(d, 935, 1003, "碰撞阈值  ≤ 0.00500", 21, MUTED)
    for x, key, name, color in [
        (1288, "gap", "全员开读", TEAL),
        (1580, "off_gap", "全员关读", MUTED),
    ]:
        gap = dta[key][t - 1, 2] if t else np.linalg.norm(p[2] - b) - 0.19
        if j is not None:
            gap = float(substeps()[t, j, "on" if key == "gap" else "off"]["gap"])
        hit = gap <= 0.005
        c = RED if hit else color
        rect(d, x, 935, x + 268, 1026, mix(c, WHITE, 0.932), 12)
        label(
            d,
            x + 18,
            957,
            name + ("  ·  重叠" if gap < 0 else "  ·  达阈值" if hit else ""),
            20,
            c,
            "bold",
        )
        label(d, x + 17, 999, f"{gap:.5f}", 32, c, "num")
    return im.resize((W, H), Image.Resampling.LANCZOS)


def run(preview=False):
    dta = dict(np.load(OUT / "快权重与轨迹.npz"))
    canvas = base(dta)
    if preview:
        for j in (0, 1, 4, 5):
            frame(dta, 47, canvas, j).save(f"/tmp/han14-frame-47-{j}.png")
        for t in (46, 148):
            frame(dta, t, canvas).save(f"/tmp/han14-frame-{t}.png")
        return
    video = OUT / "四智能体导航与快权重.mp4"
    tmp = video.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        idx = 0
        with (OUT / "视频时间轴.csv").open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "仿真步",
                    "物理子步",
                    "仿真秒",
                    "视频开始秒",
                    "视频结束秒",
                    "视频起始帧_从0编号",
                    "帧数",
                    "说明",
                ]
            )
            for t, j, count in sequence():
                fr = frame(dta, t, canvas, j)
                if t == 46:
                    fr.save(OUT / "第46步.png")
                if t == 47 and j == 1:
                    fr.save(OUT / "第47步子步1.png")
                out.writerow(
                    [
                        t,
                        j,
                        t / 10 if j is None else round((t - 1) / 10 + 0.02 * j, 2),
                        round(idx / FPS, 4),
                        round((idx + count) / FPS, 4),
                        idx,
                        count,
                        captions(t)[0] if j is None else sub_caption(t, j)[0],
                    ]
                )
                raw = fr.tobytes()
                for _ in range(count):
                    process.stdin.write(raw)
                idx += count
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Encoding failed")
    tmp.replace(video)
    print(idx, "frames", idx / FPS, "seconds")


if __name__ == "__main__":
    import sys

    run("--preview" in sys.argv)
