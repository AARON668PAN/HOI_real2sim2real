"""Build the hand-position-cost report into openResults/.

Separate page from the main gallery because it tracks one experiment: adding an explicit
absolute position cost on the hands, first targeting the wrist frame and then the palm.

    python scripts/report_handcost.py --videos <dir with the mp4s>

Videos are referenced from openResults/assets/videos/ rather than inlined -- the same
reason as the gallery, and it means the clips stay playable from the folder directly.
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")
VIDS = os.path.join(OUT, "assets/videos")

# object: (task, grip hand, human fingertip cm, [(run, heading deg, surface cm)])
CASES = {
    "floorlamp": ("搬落地灯", "右", 1.98, [
        ("改前（无手部代价）", 61.9, 10.88),
        ("瞄手腕 w=150", 71.8, 10.63),
        ("瞄掌心 w=50", 58.9, 9.51),
        ("瞄掌心 w=150", 50.4, 10.20),
        ("瞄掌心 w=400", 47.3, 9.81),
    ]),
    "tripod": ("搬三脚架", "左", 2.95, [
        ("改前", 60.2, 5.97),
        ("瞄掌心 w=150", 33.8, 5.42),
    ]),
    "clothesstand": ("搬衣架", "右", 1.26, [
        ("改前", 82.3, 7.51),
        ("瞄手腕 w=150", 42.7, 5.82),
        ("瞄掌心 w=150", 53.0, 7.70),
        ("瞄掌心 w=400", 46.8, 7.69),
    ]),
}

REGRESSION = [
    ("largebox", "抱起大箱子", "84.4", "80.2", "0.51", "0.31", "无回归"),
    ("whitechair", "搬白椅", "72.4", "73.1", "1.84", "0.11", "改善"),
]

RULED_OUT = [
    ("坐标系不一致", "直接打印代价项的两个操作数", "同系同尺度；非抓握手收敛到 1.07 cm"),
    ("杆子上采样点太少", "300 点密度统计（修正索引后）", "抓握处 15 cm 内有 20–21 个点"),
    ("权重不够大", "w=150 → w=5000（33 倍）", "结果完全相同"),
    ("物体非穿透挡住", "--no-activate-obj-non-penetration", "数值一模一样"),
    ("nominal tracking 钉住骨盆", "权重降到 0.2", "输出逐字节相同——该项此处未启用"),
    ("脚部吸附钉住", "--no-activate-foot-sticking", "仍然 7 cm"),
    ("腰部俯仰到极限", "上限 0.785 → 1.5 rad", "仍然 7 cm（93.7% 顶死是症状非病因）"),
    ("SQP 极限环", "信任域 0.2 → 0.05 → 0.02", "7.79 / 8.41 cm，反而更差"),
    ("手腕朝向没约束", "目标点从手腕换到掌心", "朝向修好（60°→34°），距离仍差"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="directory holding palm_*.mp4")
    args = ap.parse_args()
    os.makedirs(VIDS, exist_ok=True)

    r = Report(
        "手部位置代价项 — 实测",
        "在目标函数里新增一项绝对位置代价，把机器人手部拉向人体对应位置。"
        "先瞄手腕，再改成瞄掌心。默认关闭（w=0），largebox 默认路径验证过逐字节无回归。",
        base=OUT,
    )

    r.section("总览")
    r.cards([
        ("朝向", "60° → 34°", "tripod，已修好"),
        ("手部表面距离", "10.88 → 9.51 cm", "floorlamp，仍差"),
        ("回归", "0/5 变差", "largebox 0.31 · whitechair 0.11 cm"),
        ("已排除假设", f"{len(RULED_OUT)} 项", "根因仍未定位"),
    ])
    r.text(
        "<b>手腕坐标系正好落在手腕 roll 轴上</b>，绕轴旋转它几乎不动——所以位置目标在任何掌心朝向下"
        "都能满足，转手腕对目标函数完全免费。实测瞄手腕时求解器花了 71° 的 roll，"
        "却把掌心从 62° 偏到 72°（离正对物体更远）。把目标点挪到轴外的掌心"
        "（<code>hand_contact</code> 再往前 8.2 cm，手部网格最宽的指根排），"
        "人体侧改用 5 个指根关节质心，位置和朝向就耦合起来了。",
    )

    for obj, (task, hand, tip, rows) in CASES.items():
        r.section(f"{obj} — {task}（抓握手{hand}）")
        vid = os.path.join(args.videos, f"palm_{obj}.mp4")
        if os.path.exists(vid):
            r.video(vid, "左＝改前（瞄手腕）　右＝瞄掌心 w=150",
                    copy_to=os.path.join(VIDS, f"palm_{obj}.mp4"))
        r.table(
            ["配置", "掌心朝向角", "手部表面到物体", "对比人手指"],
            [[lb, f"{a:.1f}°", f"{s:.2f} cm", f"{s - tip:+.2f} cm"] for lb, a, s in rows],
            num_cols=(1, 2, 3),
        )
        r.text(f"朝向角 0° 表示手指正对物体。人手指到物体 {tip:.2f} cm，"
               f"即这条序列上「本来能有多近」。", muted=True)

    r.section("回归检查：本来就够得到的物体")
    r.table(
        ["物体", "动作", "朝向 前", "朝向 后", "表面 前", "表面 后", "判定"],
        [[o, t, f"{a0}°", f"{a1}°", f"{s0} cm", f"{s1} cm", v]
         for o, t, a0, a1, s0, s1, v in REGRESSION],
        num_cols=(2, 3, 4, 5), status_cols=(6,),
    )
    r.text("脚部指标全程未受影响：脚底穿透一律 −0.49/−0.50 cm，抬脚幅度与改前相当。", muted=True)

    r.section("已排除的假设")
    r.table(["假设", "怎么测的", "结果"], [[h, w, res] for h, w, res in RULED_OUT])

    r.section("结论")
    r.findings([
        {"title": "手掌朝向", "status": "fixed",
         "detail": "瞄掌心之后手确实转向物体：tripod 60.2°→33.8°，clothesstand 82.3°→46.8°，"
                   "floorlamp 61.9°→47.3°。之前看到的手腕内收姿态消失。"},
        {"title": "细杆物体够不到", "status": "open",
         "detail": "floorlamp 10.88→9.51 cm、tripod 5.97→5.42 cm，clothesstand 反而略差。"
                   "7–10 cm 的缺口基本还在。clothesstand 上瞄手腕（5.82）比瞄掌心（7.70）更好，"
                   "说明还有别的因素主导。"},
        {"title": "下一步", "status": "todo",
         "detail": "最反常的一点是 w=150 与 w=5000 结果完全相同——代价项已压倒整个目标函数，"
                   "残差却一动不动。这不像正常的代价平衡，更像雅可比或某个环节有问题，"
                   "下一步查这里，而不是继续调参。"},
    ])
    r.section("怎么复现")
    r.code(
        "# 瞄掌心（当前实现），w 是权重\n"
        "python examples/robot_retarget.py \\\n"
        "    --data-path data/omomo_source --task-type object_interaction \\\n"
        "    --task-name sub10_floorlamp_000 --data-format smplh \\\n"
        "    --robot hu_d04 --robot-config.robot-type hu_d04 \\\n"
        "    --task-config.object-name floorlamp --save-dir <out> \\\n"
        "    --retargeter.foot-lock.enable --retargeter.foot-lock.z-floor 0.0 \\\n"
        "    --retargeter.w-hand-position 150\n\n"
        "# 目标点位置可调（默认 0.082 m = 指根排）\n"
        "    --retargeter.hand-palm-offset 0.082\n\n"
        "# 看代价项每次迭代的残差\n"
        "R2SR_DEBUG_HAND=1 python examples/robot_retarget.py ...\n\n"
        "# 重新生成本页\n"
        "python scripts/report_handcost.py --videos <dir with palm_*.mp4>"
    )

    path = r.write(os.path.join(OUT, "hu_d04_handcost.html"))
    write_index(OUT)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB")
    print("videos ->", VIDS)


if __name__ == "__main__":
    main()
