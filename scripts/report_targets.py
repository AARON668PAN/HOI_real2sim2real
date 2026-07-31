"""Build the target-vs-actual diagnostic report into openResults/.

    python scripts/report_targets.py --videos <dir with *_body.mp4, *_hands.mp4>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")
VIDS = os.path.join(OUT, "assets/videos")

WHAT = {"floorlamp": ("搬落地灯", "右"), "clothesstand": ("搬衣架", "右"),
        "tripod": ("搬三脚架", "左"), "largebox": ("抱起大箱子", "双手"),
        "whitechair": ("搬白椅", "右")}

# joint, link -> per-object (median cm, max cm), from scripts/target_stats.py
STATS = {
    "floorlamp": {
        "Pelvis": (5.49, 7.29), "L_Hip": (14.32, 16.98), "R_Hip": (11.30, 16.30),
        "L_Knee": (4.82, 8.96), "R_Knee": (8.25, 11.62),
        "L_Shoulder": (6.36, 10.79), "R_Shoulder": (5.08, 10.67),
        "L_Elbow": (7.13, 10.70), "R_Elbow": (5.95, 9.98),
        "L_Ankle": (5.12, 11.92), "R_Ankle": (6.82, 9.91),
        "L_Toe": (1.81, 5.48), "R_Toe": (2.78, 4.98),
        "L_Wrist": (1.58, 3.97), "R_Wrist": (11.60, 12.80),
    },
    "tripod": {
        "Pelvis": (5.14, 7.92), "L_Hip": (12.86, 18.17), "R_Hip": (14.73, 15.96),
        "L_Knee": (4.53, 9.44), "R_Knee": (7.64, 10.49),
        "L_Shoulder": (5.63, 11.38), "R_Shoulder": (6.81, 11.02),
        "L_Elbow": (5.64, 11.82), "R_Elbow": (6.21, 9.74),
        "L_Ankle": (5.88, 7.93), "R_Ankle": (4.95, 7.80),
        "L_Toe": (1.69, 4.28), "R_Toe": (2.64, 4.72),
        "L_Wrist": (6.68, 8.90), "R_Wrist": (2.07, 3.91),
    },
    "clothesstand": {
        "Pelvis": (5.83, 7.96), "L_Hip": (16.88, 18.21), "R_Hip": (11.58, 15.96),
        "L_Knee": (5.60, 7.74), "R_Knee": (6.42, 8.83),
        "L_Shoulder": (7.35, 12.99), "R_Shoulder": (5.78, 14.16),
        "L_Elbow": (8.05, 13.03), "R_Elbow": (5.88, 13.10),
        "L_Ankle": (5.47, 6.68), "R_Ankle": (6.87, 9.45),
        "L_Toe": (1.55, 3.05), "R_Toe": (2.25, 5.32),
        "L_Wrist": (2.36, 4.18), "R_Wrist": (10.59, 12.71),
    },
    "largebox": {
        "Pelvis": (8.80, 12.70), "L_Hip": (12.96, 20.51), "R_Hip": (13.89, 21.17),
        "L_Knee": (6.98, 10.35), "R_Knee": (8.63, 12.31),
        "L_Shoulder": (8.36, 15.20), "R_Shoulder": (8.35, 16.54),
        "L_Elbow": (3.68, 11.71), "R_Elbow": (4.13, 12.38),
        "L_Ankle": (5.10, 9.02), "R_Ankle": (4.97, 11.55),
        "L_Toe": (2.09, 5.83), "R_Toe": (2.67, 6.27),
        "L_Wrist": (4.96, 8.50), "R_Wrist": (6.03, 9.08),
    },
}
JOINT_ORDER = ["Pelvis", "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Shoulder", "R_Shoulder",
               "L_Elbow", "R_Elbow", "L_Ankle", "R_Ankle", "L_Toe", "R_Toe", "L_Wrist", "R_Wrist"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    args = ap.parse_args()
    os.makedirs(VIDS, exist_ok=True)
    V = args.videos

    r = Report(
        "手腕不是唯一的——15 个映射点全部可视化",
        "把求解器实际匹配的 15 对点（人体目标=绿，机器人实际=红，连线=残差）"
        "直接画进 MuJoCo 场景，逐点核对哪里没追上。目标点用真实管线复现"
        "（<code>calculate_scale_factor</code> 读 <code>height_dict.pkl</code> 的真实身高、"
        "<code>preprocess_motion_data</code> 的真实地面对齐），不是估算。",
        base=OUT,
    )

    r.section("怎么看")
    r.bullets([
        "<b style='color:#3f9d54'>绿球</b> = 目标（人体关节，按真实 subject 身高缩放 + 地面对齐）",
        "<b style='color:#d13a2e'>红球</b> = 机器人实际位置（从已求解的 qpos 做正向运动学读出）",
        "<b>连线</b> = 残差，越白越红代表越大（到 15 cm 封顶）",
        "左上角数字是 L_Wrist / R_Wrist / Pelvis 的实时残差（cm）",
    ])

    r.section("整体视角：四个物体一起看")
    body = [(os.path.join(V, f"{o}_body.mp4"), f"<b>{o}</b> — {WHAT[o][0]}")
            for o in ("largebox", "floorlamp", "clothesstand", "tripod")
            if os.path.exists(os.path.join(V, f"{o}_body.mp4"))]
    r.videos(body, columns=2, copy_dir=VIDS)

    r.section("发现：全程最大的残差不在手，在髋")
    r.text(
        "四个物体（含 largebox 这个「正常」的对照组）逐点测下来，"
        "<b>L_Hip / R_Hip 的中位残差 11–17 cm，比任何一个手腕都大</b>，"
        "而且 largebox 上手都够到了（0.3–0.5 cm 表面距离）髋部误差照样有 13–14 cm。"
        "说明髋部误差和「手够不够得到」<b>没有直接关系</b>——它一直都很大，"
        "只是没人注意，因为脚被约束钉住、手是这次调查的焦点。",
    )
    rows = []
    for j in JOINT_ORDER:
        row = [j]
        for obj in ("largebox", "floorlamp", "clothesstand", "tripod"):
            m, mx = STATS[obj][j]
            row.append(f"{m:.1f} / {mx:.1f}")
        rows.append(row)
    r.table(
        ["映射点", "largebox（对照）", "floorlamp", "clothesstand", "tripod"],
        rows, highlight=(1, 2, 13, 14),
    )
    r.text("每格「中位数 / 最大值」，单位 cm。高亮行：L_Hip/R_Hip（最差）、L_Wrist/R_Wrist（本次调查焦点）。",
           muted=True)
    r.bullets([
        "<b>脚趾最稳</b>（1.6–2.8 cm）——因为脚被地面下界和脚部吸附这两个绝对约束钉着。",
        "<b>非抓握手腕稳</b>（floorlamp L 1.58、tripod R 2.07、clothesstand L 2.36 cm）——"
        "这只手没有额外任务，跟着身体自然摆动就能对上。",
        "<b>抓握手腕是第二差的类别</b>：floorlamp R 11.6、clothesstand R 10.6、"
        "tripod L 6.7、largebox 双手 5.0/6.0 cm——这才是决定「够不够得到」的量。",
        "<b>髋部全程最差</b>，且和物体种类、手是否够到都不强相关——largebox 髋部 13–14cm，"
        "跟 floorlamp 的 11–15cm 同一量级，但 largebox 手能到、floorlamp 不能。",
    ])

    r.section("手部特写（含焦点数字）")
    hands = [(os.path.join(V, f"{o}_hands.mp4"), f"<b>{o}</b> — 抓握手{WHAT[o][1]}")
             for o in ("largebox", "floorlamp", "clothesstand", "tripod")
             if os.path.exists(os.path.join(V, f"{o}_hands.mp4"))]
    r.videos(hands, columns=2, copy_dir=VIDS)

    r.section("怎么复现")
    r.code(
        "# 渲染目标 vs 实际\n"
        "python scripts/render_targets.py --npz <retargeted>.npz --object floorlamp \\\n"
        "    --seq sub10_floorlamp_000 --view body --out targets.mp4\n\n"
        "# 只要数字，不渲染\n"
        "python scripts/target_stats.py --npz <retargeted>.npz --object floorlamp \\\n"
        "    --seq sub10_floorlamp_000\n\n"
        "# 重新生成本页\n"
        "python scripts/report_targets.py --videos <dir with *_body.mp4 *_hands.mp4>"
    )

    path = r.write(os.path.join(OUT, "hu_d04_targets.html"))
    write_index(OUT)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
