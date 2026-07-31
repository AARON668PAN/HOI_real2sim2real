"""Build the current-state report into openResults/ — wrists locked, hands out of the objective.

This is the pinned configuration after reverting the wrist experiment:
  * wrist bounds clamped (the g1-style narrow bounds, axis-matched to this robot)
  * w_hand_position = 0, so the hands are not in the objective at all
  * one-sided floor bound on the foot contact frames

    python scripts/report_final.py --videos <dir with hands_*.mp4 body_*.mp4>
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")
VIDS = os.path.join(OUT, "assets/videos")

WHAT = {"floorlamp": "搬落地灯", "tripod": "搬三脚架", "clothesstand": "搬衣架",
        "largebox": "抱起大箱子并搬运", "whitechair": "搬白椅"}
# object: (grip hand, wrist jitter mrad, palm path jitter mm, hand surface cm, human fingertip cm)
STATE = {
    "largebox": ("右", 9.6, 4.66, 0.51, 0.44),
    "whitechair": ("右", 6.0, 6.52, 1.84, 0.50),
    "tripod": ("左", 39.5, 11.67, 5.97, 2.95),
    "clothesstand": ("右", 67.5, 11.26, 7.51, 1.26),
    "floorlamp": ("右", 65.2, 11.61, 10.88, 1.98),
}
# tripod, the starkest case: locked / unbounded / unbounded + hand cost
TRIPOD_CMP = [
    ("手腕锁定（当前）", "39.5", "11.67", "16.0"),
    ("手腕放开", "77.1", "11.17", "33.1"),
    ("放开 + 手掌代价", "150.5", "20.57", "47.7"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    args = ap.parse_args()
    os.makedirs(VIDS, exist_ok=True)
    V = args.videos

    r = Report(
        "HU_D04 retargeting — 当前状态",
        "手腕锁定，手掌不进优化，脚部单边地面下界。这是回退掉手腕实验之后确定下来的配置。",
        base=OUT,
    )

    r.section("配置")
    r.table(
        ["项", "值", "说明"],
        [["手腕边界", "yaw ±0.05 / pitch −0.1..+0.3 / roll −0.1..+0.2 rad",
          "比关节自身范围窄 8–31 倍，<b>有意如此</b>——它是手腕平滑的保证"],
         ["手掌代价项", "<code>w_hand_position = 0</code>（关闭）",
          "手部不进目标函数；批处理脚本无任何地方开启"],
         ["脚部地面下界", "<code>foot-lock.enable</code> + <code>z-floor 0.0</code>",
          "每帧只从下面拦住六个脚底接触点，不限制抬脚"],
         ["物体采样点", "300", "对手部距离影响 ~0.3 mm，求解慢约 1.3×"]],
    )

    r.section("手部特写（30 fps 原速）")
    r.text("看手腕是否稳定。抓握手已在下表标注。", muted=True)
    items = []
    for obj in ("largebox", "whitechair", "tripod", "clothesstand", "floorlamp"):
        p = os.path.join(V, f"hands_{obj}.mp4")
        if not os.path.exists(p):
            continue
        hand, wj, pj, surf, tip = STATE[obj]
        items.append((p, f"<b>{obj}</b> — {WHAT[obj]} · 抓握手{hand}<br>"
                         f"手腕抖动 {wj} mrad · 掌心轨迹抖动 {pj} mm · "
                         f"手部表面 {surf} cm（人手指 {tip} cm）"))
    r.videos(items, columns=2, copy_dir=VIDS)

    r.section("整体视角（15 fps）")
    body = [(os.path.join(V, f"body_{o}.mp4"),
             f"<b>{o}</b> — {WHAT[o]}")
            for o in ("largebox", "whitechair", "tripod", "clothesstand", "floorlamp")
            if os.path.exists(os.path.join(V, f"body_{o}.mp4"))]
    r.videos(body, columns=3, copy_dir=VIDS)

    r.section("为什么回退")
    r.text(
        "我先前以「手腕 84% 的帧贴在限位上」为理由放开了手腕边界，之后又给手掌加了绝对位置代价。"
        "两步都让画面里的手更抖——而我当时<b>只测了踝关节抖动，从没测过手部抖动</b>，"
        "所以指标全绿、观感变差。tripod 上三种配置的对比：",
    )
    cmp_path = os.path.join(V, "cmp3_tripod.mp4")
    if os.path.exists(cmp_path):
        r.video(cmp_path,
                "同一条 <code>sub10_tripod_000</code>。左＝手腕锁定（当前）"
                "，中＝放开边界，右＝放开 + 手掌代价。手腕 roll 扫过的角度依次 16° / 33° / 48°。",
                copy_to=os.path.join(VIDS, "cmp3_tripod.mp4"))
    r.table(
        ["配置", "手腕抖动 (mrad)", "掌心轨迹抖动 (mm)", "手腕 roll 幅度 (°)"],
        TRIPOD_CMP, num_cols=(1, 2, 3), highlight=(0,),
    )
    r.bullets([
        "「贴限位百分比」是个<b>错误的指标</b>。贴着一个窄边界不等于有缺陷——"
        "那个边界本身就是在限制手腕乱转。",
        "手掌代价项在 5 个物体里有 4 个让抖动恶化：tripod 4×、clothesstand 2×、"
        "largebox 9×、whitechair 6×；只有 floorlamp 改善。",
        "代码注释里已写明这些边界为何要窄，避免以后（包括我）再按同样理由去掉。",
    ])

    r.section("现状与未解决的部分")
    r.findings([
        {"title": "10 个物体手部已接触物体", "status": "pass",
         "detail": "手部网格表面到物体 0.1–0.8 cm，和人手指同量级甚至更好。"
                   "largebox 0.51、whitechair 1.84 cm。"},
        {"title": "3 个细杆物体够不到", "status": "open",
         "detail": "floorlamp 10.88、clothesstand 7.51、tripod 5.97 cm，人手指是 1.3–3.0 cm。"
                   "已排除坐标系、采样密度、代价权重、非穿透、nominal tracking、脚部吸附、"
                   "腰部限位、SQP 信任域、手掌朝向共九项，根因仍未定位。"
                   "按当前决定，手掌不进优化，这三个物体的缺口保持现状。"},
        {"title": "largebox 的 1765 条数据是旧配置", "status": "todo",
         "detail": "跑在加地面下界之前，脚底穿透最深 −4.8 cm、踝抖动 15 mrad。"
                   "重跑可以到 −0.5 cm / 7.4 mrad。批处理目前是停着的。"},
    ])

    path = r.write(os.path.join(OUT, "hu_d04_current.html"))
    write_index(OUT)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
