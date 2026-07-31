"""Build the arm-only post-IK report into openResults/.

    python scripts/report_postik.py --videos <dir with postik_*.mp4, body_*.mp4>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")
VIDS = os.path.join(OUT, "assets/videos")

WHAT = {"floorlamp": ("搬落地灯", "右"), "tripod": ("搬三脚架", "左"),
        "clothesstand": ("搬衣架", "右"), "largebox": ("抱起大箱子", "右"),
        "whitechair": ("搬白椅", "左")}

# obj: (target resid before/after, hand-surface min before/after,
#       wrist jitter before/after, palm jitter before/after)
STATS = {
    "floorlamp":    (11.66, 0.0004, 7.52, 0.04, 38.9, 4.1, 7.30, 2.94),
    "tripod":       (8.02, 0.0004, 5.48, 0.03, 64.8, 12.3, 11.28, 5.16),
    "clothesstand": (11.50, 0.0004, 2.66, 0.01, 42.6, 8.5, 10.23, 6.72),
    "largebox":     (6.03, 0.0005, 0.06, 0.01, 9.6, 31.2, 4.66, 4.71),
    "whitechair":   (4.98, 0.0004, 0.03, 0.02, 5.2, 11.1, 6.44, 4.43),
}
WINNERS = ("floorlamp", "tripod", "clothesstand")

FOOT = [  # obj, sole, lift, slide, ankle jitter -- identical before and after
    ("floorlamp", "−0.49", "5.32", "627", "48.8"),
    ("tripod", "−0.50", "5.22", "371", "49.5"),
    ("clothesstand", "−0.50", "2.76", "152", "39.7"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    args = ap.parse_args()
    os.makedirs(VIDS, exist_ok=True)
    V = args.videos

    r = Report(
        "手臂后处理 IK — 手终于碰到物体了",
        "retargeting 照常跑完（身体/腿/脚都对），然后只对手臂 7 个关节做一次 IK，"
        "把手放到人体手腕的目标位置。腿、脚、基座按构造完全不动。",
        base=OUT,
    )

    r.section("为什么不是往目标函数里加代价项")
    r.text(
        "Laplacian 项匹配的是<b>形状</b>（每个顶点相对其 Delaunay 邻居质心的偏移），"
        "从不要求任何顶点处于某个绝对位置。所以手最后落在哪是副产品——"
        "tripod 落在 8.0 cm、floorlamp 落在 11.8 cm，这个差别<b>没有物理原因</b>。",
    )
    r.text(
        "把绝对位置做成和它竞争的代价项，是在手这个顶点上制造真实的双目标取舍，"
        "调权重的结果很糟：w=60 给 10.5 cm，w=150 反而 12.5 cm（非单调），手腕抖动涨 1.5–2 倍。",
    )
    r.findings([
        {"title": "决定性实验：纯 IK", "status": "pass",
         "detail": "把除手臂外所有关节冻结在已解出的姿态，只动 7 个手臂关节、"
                   "只最小化手到目标的距离——<b>四个物体全部达到 0.0 cm</b>，"
                   "用的还是夹死的手腕。floorlamp 中位误差 0.0005 cm、最大 0.0089 cm，"
                   "221 帧无一超过 1 cm，零边界越界。"
                   "<br><br>这说明：解就在可行域里，而且<b>不需要任何取舍</b>——"
                   "只要按优先级排序（手臂自由度上位置优先）而不是按权重折中。"
                   "这也一次性排除了手腕限位（夹死/放开都是 0.0）、可达范围、"
                   "小臂长度（几何下界仅 1.2 cm）、采样密度、腰部限位。"},
    ])
    r.text(
        "<b>需要澄清的一点：我没有验证「靠目标函数原理上做不到」</b>，"
        "只验证了我那个写法做不好。权重扫描的非单调结果指向的是 SQP 条件数问题，"
        "不是原理限制。形状匹配定全局姿态 + IK 保末端精度，是 retargeting 里常见的两段式做法。",
        muted=True,
    )

    r.section("三个原本够不到的物体：全部贴上了")
    items = []
    for obj in WINNERS:
        p = os.path.join(V, f"postik_{obj}.mp4")
        if not os.path.exists(p):
            continue
        tb, ta, sb, sa, wb, wa, pb, pa = STATS[obj]
        items.append((p, f"<b>{obj}</b> — {WHAT[obj][0]} · 抓握手{WHAT[obj][1]}<br>"
                         f"手到目标 {tb:.2f} → <b>{ta:.4f}</b> cm · "
                         f"手部表面最近 {sb:.2f} → <b>{sa:.2f}</b> cm<br>"
                         f"手腕抖动 {wb:.1f} → <b>{wa:.1f}</b> mrad"))
    r.videos(items, columns=2, copy_dir=VIDS)

    r.section("全部五个物体的数据")
    rows = []
    for obj in ("floorlamp", "tripod", "clothesstand", "largebox", "whitechair"):
        tb, ta, sb, sa, wb, wa, pb, pa = STATS[obj]
        verdict = "大幅改善" if obj in WINNERS else "抖动变差"
        rows.append([obj, f"{tb:.2f} → {ta:.4f}", f"{sb:.2f} → {sa:.2f}",
                     f"{wb:.1f} → {wa:.1f}", f"{pb:.2f} → {pa:.2f}", verdict])
    r.table(
        ["物体", "手到目标 (cm)", "手部表面最近 (cm)", "手腕抖动 (mrad)",
         "掌心轨迹抖动 (mm)", "判定"],
        rows, status_cols=(5,), highlight=(0, 1, 2),
    )
    r.bullets([
        "<b>手到目标全部归零</b>（0.0004–0.0005 cm），五个物体无例外。",
        "<b>手部表面最近距离全部 ≤ 0.04 cm</b>——真正贴上物体，而且是正值，"
        "没有穿模（这项检查是特意加的：IK 只管拉近目标，有把手推进物体内部的风险）。",
        "<b>三个问题物体的抖动反而大幅下降</b>（floorlamp 好 9.5 倍）。原因说得通："
        "手从「Laplacian 的折中位置」改成跟着人手腕的真实轨迹走，而人的轨迹本身是平滑的。",
        "<b>largebox / whitechair 抖动变差</b>（9.6→31.2、5.2→11.1 mrad）。"
        "这两个本来手就已经贴在物体上（0.06 / 0.03 cm），IK 在为微小收益折腾。",
    ])

    r.section("脚部指标：逐位相同")
    r.text("只动手臂关节，腿/脚/基座按构造不可能被影响。实测确认到最后一位数字：", muted=True)
    r.table(
        ["物体", "脚底最深 (cm)", "抬脚最高 (cm)", "滑动 (cm)", "踝抖动 (mrad)"],
        [[o, s, li, sl, aj] for o, s, li, sl, aj in FOOT], num_cols=(1, 2, 3, 4),
    )

    r.section("整体视角")
    body = [(os.path.join(V, f"body_{o}.mp4"), f"<b>{o}</b> — {WHAT[o][0]}")
            for o in ("floorlamp", "tripod", "largebox")
            if os.path.exists(os.path.join(V, f"body_{o}.mp4"))]
    r.videos(body, columns=3, copy_dir=VIDS)
    p = os.path.join(V, "postik_largebox.mp4")
    if os.path.exists(p):
        r.text("largebox 的退化近看（本来就贴着物体，IK 反而引入了多余运动）：")
        r.video(p, "<b>largebox</b> 手部特写 — 抖动 9.6 → 31.2 mrad",
                copy_to=os.path.join(VIDS, "postik_largebox.mp4"))

    r.section("建议的使用策略")
    r.findings([
        {"title": "按基线误差选择性启用", "status": "todo",
         "detail": "数据很清楚：手离目标远（>8 cm）时后处理 IK 是大赢，"
                   "手已经贴上物体时是净亏。自然的策略是设一个阈值——"
                   "只在抓握手基线残差超过某个值时才做修正，largebox/whitechair 这类直接跳过。"
                   "也可以只修抓握手而不是两只手（目前是两只都修）。"},
        {"title": "尚未验证的部分", "status": "open",
         "detail": "自碰撞没有检查（IK 只约束关节限位和手到目标，理论上可能让手臂穿过躯干）；"
                   "只在每个物体一条序列上测过；largebox 的基线用的是 npz2 那批"
                   "（手腕放开时期跑的），不是当前默认。"},
    ])

    r.section("怎么复现")
    r.code(
        "python scripts/postprocess_ik.py \\\n"
        "    --npz <retargeted>.npz --object floorlamp \\\n"
        "    --seq sub10_floorlamp_000 --out <corrected>.npz\n\n"
        "# 只修抓握手（默认两只手都修）\n"
        "    --hands grip\n\n"
        "# 重新生成本页\n"
        "python scripts/report_postik.py --videos <dir with postik_*.mp4 body_*.mp4>"
    )

    path = r.write(os.path.join(OUT, "hu_d04_postik.html"))
    write_index(OUT)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
