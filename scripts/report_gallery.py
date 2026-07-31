"""Build the video gallery for the pinned HU_D04 retargeting pipeline.

One clip per object plus the close-ups that answer the questions actually being asked --
does a foot go under the floor, does a hand reach the object -- with the measurements
from `scripts/traj_metrics.py` beside them, so every number in the table has a video you
can check it against.

Clips are copied next to the html rather than base64-embedded: twenty-five of them would
make a 30 MB page that has to decode before the first frame plays.

    python scripts/report_gallery.py \
        --gallery /path/to/gallery      # holds mp4/, metrics_all.json
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")

# Every object's sequence count in the OMOMO source, so the gallery says what each clip
# is a sample of rather than implying it is all there is.
SRC_TOTAL = {
    "largebox": 329, "woodchair": 442, "whitechair": 449, "tripod": 459,
    "smalltable": 355, "clothesstand": 344, "floorlamp": 336, "largetable": 334,
    "suitcase": 332, "trashcan": 319, "plasticbox": 304, "smallbox": 243, "monitor": 175,
}

# Which objects needed the 5 cm penetration tolerance to be feasible at all. These are
# the sit-down / lift-from-the-floor clips whose first frames start with the human's feet
# a few centimetres inside the ground plane.
LOOSE_TOL = {"whitechair", "woodchair", "largetable"}

WHAT = {
    "largebox": "抱起大箱子并搬运",
    "woodchair": "搬动木椅",
    "whitechair": "搬动白椅",
    "largetable": "抬起大桌",
    "smalltable": "搬动小桌",
    "monitor": "搬显示器",
    "suitcase": "提行李箱",
    "trashcan": "搬垃圾桶",
    "plasticbox": "搬塑料箱",
    "smallbox": "搬小箱子",
    "floorlamp": "搬落地灯",
    "tripod": "搬三脚架",
    "clothesstand": "搬衣架",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--out", default=os.path.join(OUT, "hu_d04_video_gallery.html"))
    args = ap.parse_args()

    mp4 = os.path.join(args.gallery, "mp4")
    vids = os.path.join(OUT, "assets/videos")
    met = {}
    p = os.path.join(args.gallery, "metrics_all.json")
    if os.path.exists(p):
        met = json.load(open(p))

    r = Report(
        "HU_D04 retargeting 视频集",
        "统一用固定下来的 pipeline（单边地面下界）重跑，13 种物体各取一条序列。"
        "每个数字都有对应的视频可以核对。",
        base=OUT,
    )

    ok = sorted(f for f in glob.glob(os.path.join(mp4, "obj_*.mp4")))
    lifts = [m["lift_max_cm"] for m in met.values() if "lift_max_cm" in m]
    soles = [m["sole_z_min_cm"] for m in met.values() if "sole_z_min_cm" in m]

    surf = [m["hand_surface_med_cm"] for m in met.values()
            if m.get("hand_surface_med_cm") is not None]
    touching = sum(1 for s in surf if s < 1.0)
    r.section("总览")
    r.cards([
        ("物体种类", f"{len(ok)}/13", "全部跑通"),
        ("脚底穿透", f"{max(soles):+.2f} cm" if soles else "-", "约束容差 0.5 cm"),
        ("抬脚幅度", f"{min(lifts):.1f}–{max(lifts):.1f} cm" if lifts else "-", "步态保留"),
        ("手已接触物体", f"{touching}/{len(surf)}" if surf else "-", "手部网格表面 < 1 cm"),
        ("视频数", len(glob.glob(os.path.join(mp4, "*.mp4"))), "整体 / 脚部 / 手部 / 对照"),
    ])
    r.text(
        "固定下来的配置只加了一条约束：<code>--retargeter.foot-lock.enable "
        "--retargeter.foot-lock.z-floor 0.0</code>，不给 <code>windows</code>。"
        "语义是每一帧、只从下面拦住六个脚底接触点，不限制抬脚、不限制水平移动。"
        "上游那套双边钉死（给 windows）在此保持原样，只是我们不用。",
    )

    # -- human vs robot, the only render that separates defect from fidelity --
    pairs = sorted(glob.glob(os.path.join(mp4, "pair_*.mp4")))
    if pairs:
        r.section("人体 vs 机器人")
        r.text(
            "左边是 OMOMO 原始人体骨架（红球=手腕，也就是 retargeting 的映射目标；黄球=手指；"
            "蓝球=躯干），右边是同一帧的 HU_D04。看起来"
            "奇怪的姿态到底是 retargeting 的问题还是原始动作本来如此，只有这个对照能分开。",
        )
        r.videos([(f, f"<b>{os.path.basename(f)[5:-4]}</b>") for f in pairs],
                 columns=2, copy_dir=vids)
        r.bullets([
            "<b>largetable</b>：机器人几乎折成 90° 趴在桌上，看单独视频会以为解坏了。"
            "对照左边——人本身就是弯腰双手撑住桌沿在抬，机器人是忠实复现，只是腰只有一个 pitch，"
            "所以把整个躯干都压下去了。这条序列 96 帧几乎不迈步，"
            "所以 <code>lift_max</code> 只有 0.6 cm，不是约束造成的。",
            "<b>tripod</b>：人是双手（黄色手指）握住立杆，红色手腕球正好贴在杆上；"
            "机器人的手停在离杆 9 cm 的地方，因为映射目标是手腕而不是手掌。"
            "这就是手部差距在画面上的样子。",
            "<b>tripod / floorlamp</b>：机器人的脚踩在三脚架张开的支腿上——人在原始数据里也是"
            "这么站的，属于忠实复现，不是穿模。",
        ])

    # -- the before/after that motivates the whole thing ----------------------
    r.section("对照：加地面下界前后")
    for f, cap in (
        ("cmp3_feet.mp4",
         "脚部特写，同一条 <code>sub3_largebox_003</code>。左：无地面约束，脚底最深 "
         "−4.1 cm。中：上游双边钉死，穿透消失但抬脚只剩 0.5 cm，等于不让走路。"
         "右：单边下界，穿透同样消失、抬脚 6.2 cm 保留。"
         "球体颜色：绿=在地面之上，黄=在 5 mm 求解容差内，红=真正穿透。"),
        ("cmp3_body.mp4",
         "同三者的整体视角。中间那条的脚几乎贴地滑行，水平滑动量是另两条的两倍。"),
        ("cmp_feet.mp4",
         "只留前后两栏、画面更大的版本，方便看脚跟落地的瞬间。"),
    ):
        r.video(os.path.join(mp4, f), cap, copy_to=os.path.join(vids, f))

    r.section("指标对照")
    r.text(
        "定义在 <code>scripts/traj_metrics.py</code> 里，六个脚底接触点、四个踝关节一起统计，"
        "所以数值尺度和之前临时脚本算的不同（结论顺序一致）。",
        muted=True,
    )
    r.table(
        ["配置", "脚底最深 (cm)", "抬脚最高 (cm)", "支撑滑动 (cm)", "踝抖动 (mrad)", "手-物 (cm)"],
        [
            ["无地面约束（原默认）", "−4.12", "6.36", "593.4", "51.8", "4.59"],
            ["双边钉死（上游 windows）", "−0.50", "0.51", "1313.3", "20.7", "4.47"],
            ["<b>单边下界（固定方案）</b>", "<b>−0.50</b>", "<b>6.18</b>", "<b>624.0</b>",
             "<b>29.4</b>", "<b>4.58</b>"],
        ],
        num_cols=(1, 2, 3, 4, 5),
        highlight=(2,),
    )
    r.bullets([
        "穿透 −4.12 → −0.50 cm，正好等于约束容差 <code>tolerance=5e-3</code>，说明约束在按定义生效。",
        "抬脚 6.36 → 6.18 cm，几乎无损；双边钉死掉到 0.51 cm，步态被抹平。",
        "滑动 593 → 624 cm（+5%）；双边钉死 1313 cm（+121%），脚被压在地面上只能滑。",
        "踝抖动 51.8 → 29.4 mrad。双边钉死更低（20.7），但那是因为脚不动了。",
        "手-物距离三者一致，说明这条约束没有挤占上肢的跟踪精度。",
    ])

    # -- per object -----------------------------------------------------------
    r.section("13 种物体各一条")
    r.text("整体视角，15 fps（每 2 帧取 1）。标题是序列名。", muted=True)
    items = []
    for f in ok:
        obj = os.path.basename(f)[len("obj_"):-len(".mp4")]
        m = met.get(obj, {})
        tag = " · 5 cm 容差" if obj in LOOSE_TOL else ""
        items.append((f,
                      f"<b>{obj}</b> — {WHAT.get(obj, '')}{tag}<br>"
                      f"脚底 {m.get('sole_z_min_cm', '?')} cm · 抬脚 {m.get('lift_max_cm', '?')} cm · "
                      f"踝抖动 {m.get('ankle_jitter_mrad', '?')} mrad · "
                      f"手部表面 {m.get('hand_surface_med_cm', '?')} cm"))
    r.videos(items, columns=3, copy_dir=vids)

    r.section("逐物体测量")
    r.text(
        "<b>手部表面</b>是手部网格顶点到物体网格的最近距离（会碰撞的那个量）；"
        "<b>手腕坐标系</b>是旧口径，映射目标那个点，比手部表面远 3–6 cm。"
        "两个都列出来，因为之前所有结论都建立在后者上。", muted=True,
    )
    rows = []
    for obj in sorted(met):
        m = met[obj]
        rows.append([
            obj, WHAT.get(obj, ""), m.get("frames", "?"),
            m.get("sole_z_min_cm", "?"), m.get("mesh_z_min_cm", "?"),
            m.get("lift_max_cm", "?"), m.get("slide_cm", "?"),
            m.get("ankle_jitter_mrad", "?"),
            m.get("hand_surface_med_cm", "?"), m.get("hand_surface_min_cm", "?"),
            m.get("hand_gap_med_cm", "?"),
            "5 cm" if obj in LOOSE_TOL else "1 mm",
        ])
    r.table(
        ["物体", "动作", "帧数", "脚底最深", "脚网格最深", "抬脚最高", "滑动",
         "踝抖动", "手部表面中位", "手部表面最近", "手腕坐标系中位", "穿透容差"],
        rows, num_cols=tuple(range(2, 11)),
    )
    r.bullets([
        "<b>脚底最深</b>一栏 13 个物体全部落在 −0.50 cm，就是容差本身：约束是硬的，"
        "和动作类型无关。",
        "<b>脚网格最深</b>比它低 0.6–3.1 cm，因为受约束的是六个接触点（脚底平面），"
        "脚掌网格的边角在踝翻转时还会更低。视觉上是脚尖轻微陷进地面，"
        "这一层留给下游 RL 跟踪策略处理，不适合再往上抬地面——那样平地站立会变成悬空。",
        "三个用 5 cm 穿透容差的物体（whitechair / woodchair / largetable）脚网格更深"
        "（−1.8 到 −3.1 cm），因为对 hu_d04 而言 ground 就在非穿透约束的物体列表里，"
        "放宽容差同时放宽了地面。所以 5 cm 只能当 1 mm 不可行时的兜底，不能全局默认。",
        "<b>largetable</b> 抬脚只有 0.6 cm，是这条序列本身几乎不迈步（96 帧抬桌），不是约束造成的。",
    ])

    # -- close-ups ------------------------------------------------------------
    feet = sorted(glob.glob(os.path.join(mp4, "feet_*.mp4")))
    if feet:
        r.section("脚部特写")
        r.text("30 fps 原速。球体颜色：绿=地面之上，黄=在 5 mm 容差内，红=真正穿透。", muted=True)
        r.videos([(f, f"<b>{os.path.basename(f)[5:-4]}</b> — "
                      f"脚底 {met.get(os.path.basename(f)[5:-4], {}).get('sole_z_min_cm', '?')} cm")
                  for f in feet], columns=2, copy_dir=vids)

    hands = sorted(glob.glob(os.path.join(mp4, "hands_*.mp4")))
    if hands:
        r.section("手部特写")
        r.text(
            "这里是还没解决的部分。retargeting 把人体 <code>L_Wrist</code> 映射到机器人手部"
            "坐标系，而人推/抱物体是用手掌，所以机器人的手停在离物体 0.8–13.9 cm 的地方。"
            "largebox 4.6 cm、woodchair 0.8 cm 还算贴合；floorlamp 13.9 cm、"
            "clothesstand 11.6 cm 明显够不着——那两类物体人是用手指捏握细杆的。",
            muted=False,
        )
        r.videos([(f, f"<b>{os.path.basename(f)[6:-4]}</b> — "
                      f"手-物最近 {met.get(os.path.basename(f)[6:-4], {}).get('hand_gap_min_cm', '?')} cm · "
                      f"中位 {met.get(os.path.basename(f)[6:-4], {}).get('hand_gap_med_cm', '?')} cm")
                  for f in hands], columns=2, copy_dir=vids)

    # -- why floorlamp and clothesstand are the two worst ---------------------
    r.section("为什么 floorlamp / clothesstand 手离得最远")
    r.findings([
        {"title": "先纠正一个测量错误：之前的“手-物距离”量的是手腕，不是手",
         "status": "fixed",
         "detail": "新的 description 把一只张开的手<b>烘进了 <code>*_wrist_roll_link</code> 的网格</b>"
                   "——这个网格沿 −z 长 <b>26.2 cm</b>（截面：z −0.24..−0.20 处 7.1×4.3 cm 是指尖，"
                   "−0.16..−0.12 处 8.6×5.8 cm 是掌心最宽处，−0.08..−0.04 处才是手腕）。"
                   "而 <code>*_hand_contact</code> / <code>*_hand_manip</code>（厂商自带的两个坐标系，"
                   "也是 retargeting 映射 <code>L_Wrist</code> 的目标）都在 z = −0.058，"
                   "<b>离指尖端还有 17.5 cm</b>。所以之前每一个“手-物 x cm”都是在描述一个手腕位置的"
                   "坐标系，而手还往前伸了 17.5 cm。按<b>手部网格表面</b>重测："},
    ])
    r.table(
        ["物体", "contact frame（旧口径）", "手部网格表面", "表面最近", "人手指-物", "结论"],
        [
            ["woodchair", "3.64", "<b>0.11</b>", "0.01", "3.10", "已接触"],
            ["largebox", "5.37", "<b>0.29</b>", "0.06", "0.44", "已接触"],
            ["whitechair", "4.94", "<b>0.81</b>", "0.03", "0.50", "已接触"],
            ["tripod", "9.26", "5.99", "4.96", "2.95", "真的差 6 cm"],
            ["clothesstand", "12.20", "7.51", "3.52", "1.26", "真的差 7.5 cm"],
            ["floorlamp", "14.13", "<b>10.88</b>", "10.21", "1.98", "真的差 11 cm"],
        ],
        num_cols=(1, 2, 3, 4),
    )
    r.text(
        "人的手腕到指尖约 18–19 cm，机器人 17.5 cm，两边几乎一样——所以 wrist→wrist 的映射本身"
        "是自洽的，机器人的手指确实落在人手指落的地方附近。"
        "<b>largebox / woodchair / whitechair 根本没有够不到的问题</b>（手部表面 1–8 mm，"
        "和人手指同量级甚至更好）。"
        "真正够不到的只有 <b>floorlamp（10.9 cm）、clothesstand（7.5 cm）、tripod（6.0 cm）</b>"
        "这三个细杆类物体。下面的分析针对这三个。",
    )
    r.text(
        "基线：算法映射的是人的<b>手腕关节</b>，而人是用手指抓握的，"
        "所以<b>人自己的手腕</b>离物体表面就有 3.5–11.9 cm（同一帧手指只有 0.35–3.10 cm）。"
        "机器人手部差距要减掉这个基线才是真正的误差。下面这张表用的是旧的 frame 口径，"
        "因为残差比较需要两边同口径，而人体只有关节没有网格。",
    )
    r.table(
        ["物体", "机器人手-物", "人手腕-物", "残差", "人手指-物"],
        [
            ["floorlamp", "14.15", "6.57", "<b>+7.58</b>", "1.98"],
            ["clothesstand", "12.98", "6.11", "<b>+6.87</b>", "1.26"],
            ["plasticbox", "4.65", "10.80", "<b>−6.15</b>", "0.82"],
            ["tripod", "10.59", "6.37", "+4.22", "2.95"],
            ["woodchair", "3.86", "7.90", "−4.04", "3.10"],
            ["trashcan", "8.00", "11.92", "−3.92", "0.42"],
            ["largetable", "4.49", "7.15", "−2.66", "0.35"],
            ["suitcase", "4.85", "7.33", "−2.48", "0.79"],
            ["smalltable", "8.88", "11.35", "−2.47", "1.58"],
            ["monitor", "5.61", "7.64", "−2.03", "1.32"],
            ["largebox", "5.39", "3.47", "+1.92", "0.44"],
            ["smallbox", "6.58", "6.80", "−0.22", "1.76"],
            ["whitechair", "4.98", "4.97", "+0.01", "0.50"],
        ],
        num_cols=(1, 2, 3, 4), highlight=(0, 1, 2),
    )
    r.text(
        "残差平均 |3.43| cm，<b>正负都有</b>。floorlamp 和 clothesstand 是两个最大的正残差——"
        "误差方向朝外，两项相加所以看着最明显。plasticbox 的 −6.15 cm 一样大，"
        "只是方向朝里（手比人的手腕还贴近物体 6 cm），看视频反而觉得挺好。"
        "<b>也就是说这个量根本没被控制</b>，它只是没被约束的残差，符号是随机的。",
    )
    r.text("直接测每个顶点的误差就能看清——问题不在手上：", muted=True)
    r.table(
        ["顶点", "floorlamp", "clothesstand", "woodchair", "largebox", "tripod"],
        [
            ["Pelvis", "7.9", "6.2", "7.1", "9.6", "5.9"],
            ["L_Hip / R_Hip", "12.0 / 8.7", "12.3 / 8.6", "11.1 / 10.9", "8.7 / 11.3", "9.2 / 10.0"],
            ["L_Knee / R_Knee", "5.3 / 6.7", "3.3 / 6.9", "6.2 / 6.4", "9.4 / 12.2", "6.7 / 8.0"],
            ["L_Shoulder / R_Shoulder", "6.3 / 6.3", "5.0 / 6.2", "6.1 / 6.1", "6.7 / 9.8", "5.4 / 4.9"],
            ["L_Elbow / R_Elbow", "5.4 / 8.5", "4.1 / 8.0", "5.6 / 3.9", "5.6 / 6.1", "5.2 / 2.7"],
            ["L_Ankle / R_Ankle", "6.1 / 7.0", "4.7 / 6.8", "3.7 / 3.2", "6.5 / 6.2", "4.6 / 4.5"],
            ["<b>L_Wrist / R_Wrist</b>", "<b>5.2 / 14.2</b>", "<b>4.2 / 10.4</b>", "4.6 / 4.1",
             "7.9 / 10.7", "7.6 / 5.5"],
        ],
        num_cols=(1, 2, 3, 4, 5),
    )
    r.text(
        "15 个映射顶点<b>每一个</b>都偏 3–14 cm，髋 8.6–12.3、膝 3.3–12.2、骨盆 5.9–9.6。"
        "手不特殊，只是手旁边有物体、偏了看得见而已。原因在目标函数里："
        "它只匹配 <b>Laplacian 坐标</b>（每个顶点相对其 Delaunay 邻居质心的偏移），"
        "外加对 <code>q_a[0:19]</code>（浮动基 + 12 个腿关节）的关节空间 nominal 跟踪。"
        "<b>上半身没有任何绝对位置项</b>——Laplacian 是相对量，形状对上了绝对位置可以整体漂移。",
    )
    r.findings([
        {"title": "够不着（手臂长度不足）", "status": "invalid",
         "detail": "缩放后人体要求的 |肩→手腕| 中位 45–49 cm、最大 51.1 cm；"
                   "机器人手臂 52.5 cm。<b>5 条序列 0% 的帧超出</b>。不是够不着。"},
        {"title": "手腕被夹死", "status": "fixed",
         "detail": "是真的，已经放开——见下一节。不是手部差距的主因（只贡献 0–1.3 cm），"
                   "但夹得确实太死：我给的边界比关节自身范围窄 8–31 倍。"},
        {"title": "物体采样点太稀", "status": "partial",
         "detail": "物体侧原本只有 100 个点、按<b>面积</b>均匀采样，floorlamp 0.37 m² 摊在 "
                   "1.72 m 上，抓握处 10 cm 内只落到 4 个点（largebox 是 9 个）。"
                   "提到 800：floorlamp 残差 +7.67 → +7.64（<b>0.3 mm</b>），"
                   "clothesstand +7.24 → +6.35。方向对但量级不够，默认已改成 300。"},
        {"title": "上半身没有绝对位置项", "status": "open",
         "detail": "这才是根因。<code>nominal_tracking_indices</code> 只覆盖 "
                   "<code>np.arange(19)</code>=基座+腿；手臂完全交给 Laplacian。"
                   "修法是加一项任务空间代价，把 <code>left/right_hand_contact</code> 拉向"
                   "缩放后人体手腕在物体系下的位置——数据在 <code>retarget_motion</code> 里"
                   "已经算好了（<code>human_mapped_joints_in_object</code>），"
                   "需要往 <code>solve_single_iteration</code> 传两层。"
                   "代价是牺牲一部分 Laplacian 保真度，会改变全部数据，所以先报给你定。"},
    ])

    # -- what changed as a result ---------------------------------------------
    r.section("已改：放开手腕 + 提高物体采样密度")
    r.text(
        "先纠正我上一轮的一个测量错误：我说“放开手腕会让手掌翻转回来（贴限位 84% → 86%）”，"
        "那是拿<b>夹死时的阈值</b>（yaw ±0.05 等）去衡量已经放开的变体——那时候 ±0.05 早就不是限位了，"
        "只是个随便选的门槛。按<b>各变体真正生效的边界</b>重测，结论正好相反。",
    )
    r.table(
        ["变体", "手腕边界", "MANUAL_COST", "手-物 (clothesstand / floorlamp)",
         "贴限位", "手腕行程 p95"],
        [
            ["原配置", "夹死（比关节范围窄 8–31×）", "有", "12.98 / 14.15",
             "84% / 34%", "5.7° / 11.5°"],
            ["只去掉 cost", "夹死", "无", "12.96 / 14.16", "95% / 91%", "17.2° / 11.5°"],
            ["<b>放开边界（已采用）</b>", "<b>关节自身范围</b>", "<b>有</b>",
             "<b>12.77 / 14.14</b>", "<b>0% / 0%</b>", "<b>28.3° / 27.4°</b>"],
            ["两个都去掉", "关节自身范围", "无", "13.61 / 14.77", "63% / 78%", "90° / 90°"],
        ],
        status_cols=(), highlight=(2,),
    )
    r.text(
        "所以：<b>夹死的边界本身就是那个“限位”</b>——“手腕贴在极限上”大部分时候贴的是我给的这个数，"
        "不是任何物理极限。真正防止翻转的是 <code>MANUAL_COST</code> 的向零阻尼："
        "把它去掉，关节直接跑到机械止点（行程 90°、贴限位 63–78%）。"
        "边界放开 + 保留阻尼，则<b>一次都不贴限位</b>，行程还涨了 2–5 倍。",
    )
    r.text("六个物体上的联合验证（同时含采样 100 → 300）：", muted=True)
    r.table(
        ["物体", "手-物 old", "new", "人手腕", "残差 old", "new", "贴限位 old", "new",
         "手腕行程 old", "new", "脚底 new", "抬脚 new"],
        [
            ["tripod", "10.59", "<b>9.26</b>", "6.37", "+4.22", "<b>+2.89</b>",
             "79%", "<b>0%</b>", "11.5°", "<b>27.8°</b>", "−0.49", "5.24"],
            ["clothesstand", "12.98", "<b>12.20</b>", "6.11", "+6.87", "<b>+6.09</b>",
             "84%", "<b>0%</b>", "5.7°", "<b>28.0°</b>", "−0.49", "2.73"],
            ["floorlamp", "14.15", "14.13", "6.57", "+7.58", "+7.56",
             "34%", "<b>0%</b>", "11.5°", "<b>27.7°</b>", "−0.49", "5.31"],
            ["largebox", "5.39", "5.37", "3.47", "+1.92", "+1.90",
             "54%", "<b>0%</b>", "11.7°", "<b>18.5°</b>", "−0.50", "5.73"],
            ["woodchair", "3.86", "<b>3.64</b>", "7.90", "−4.04", "−4.26",
             "1%", "<b>0%</b>", "6.2°", "6.9°", "−0.50", "4.94"],
            ["whitechair", "4.98", "4.94", "4.97", "+0.01", "−0.03",
             "5%", "<b>0%</b>", "5.4°", "8.5°", "−0.50", "3.71"],
        ],
        num_cols=tuple(range(1, 12)),
    )
    r.bullets([
        "<b>贴限位 84/79/54/34/5/1% → 全部 0%</b>。六个物体、十二个手腕自由度，一次都不贴。",
        "手腕行程 5.4–11.7° → 6.9–28.0°，手腕真的开始动了。",
        "手-物：tripod −1.33 cm、clothesstand −0.78 cm、woodchair −0.22 cm；"
        "floorlamp / largebox / whitechair 基本不动。"
        "符合诊断——floorlamp 的残差主要来自上半身漂移，不是手腕。",
        "脚底穿透仍是 −0.49/−0.50 cm、抬脚 2.7–5.7 cm，两项改动<b>没有碰到腿</b>，符合预期。",
        "求解时间 30–62 s → 38–81 s，约 1.3 倍，主要来自采样点变多。",
    ])
    wrist_vids = sorted(glob.glob(os.path.join(mp4, "wrist_*.mp4")))
    if wrist_vids:
        r.text("手部特写对照，左=原配置，右=放开手腕 + 300 采样点：")
        r.videos([(f, f"<b>{os.path.basename(f)[6:-4]}</b>") for f in wrist_vids],
                 columns=2, copy_dir=vids)

    r.section("顺带修掉的两个坑")
    r.findings([
        {"title": "--robot-config.* 全部被静默丢弃", "status": "fixed",
         "detail": "两个驱动里都有 <code>if cfg.robot_config.robot_type != robot: "
                   "cfg.robot_config = RobotConfig(robot_type=robot)</code>。"
                   "<code>--robot</code> 和 <code>robot_type</code> 的默认值都是 g1，"
                   "所以只要 <code>--robot hu_d04</code>，这一行就必然执行，"
                   "把命令行上所有 <code>--robot-config.*</code> 覆盖一起重置掉。"
                   "我第一轮手腕消融四个变体跑出<b>逐字节相同</b>的结果就是撞在这里。"
                   "这两个配置的每个按机器人取值的字段都是 property 懒解析的，"
                   "所以改成 <code>replace(cfg.robot_config, robot_type=robot)</code> 即可。"},
        {"title": "object_sample_count 硬编码", "status": "fixed",
         "detail": "<code>sample_count=100</code> 写死在 <code>setup_task_objects</code> 里，"
                   "现在是 <code>TaskConfig.object_sample_count</code>，默认 300。"},
    ])

    r.section("“上半身没有绝对位置项”是什么意思")
    r.text("每一帧解一个 QP，变量是关节增量 <code>dq</code>。目标函数只有四项：")
    r.code(
        "obj_terms.append(cp.sum_squares(cp.multiply(sqrt_w3, lap_var - target_lap_vec)))"
        "   # 1 Laplacian 匹配\n"
        "if w_nominal_tracking > 0:\n"
        "    idx = np.array(self.track_nominal_indices)        # = np.arange(19)"
        "  基座 7 + 腿 12\n"
        "    z = dqa[idx] - (q_a_nominal[idx] - q_a_n_last[idx])\n"
        "    obj_terms.append(w_nominal_tracking * cp.sum_squares(z))"
        "                    # 2 关节空间跟踪\n"
        "obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Qd), dqa + q_a_n_last)))"
        "     # 3 拉向零\n"
        "obj_terms.append(self.smooth_weight * cp.sum_squares(dqa - dqa_smooth))"
        "         # 4 帧间平滑"
    )
    r.text(
        "约束是关节限位、非穿透、脚部吸附、以及我加的地面下界。"
        "<b>没有任何一项形如 <code>‖p_hand(q) − p_target‖²</code>。</b>",
    )
    r.text(
        "交互网格 = 15 个机器人顶点（骨盆/髋/膝/踝/趾/肩/肘/手 各一个 link）+ 物体表面采样点，"
        "一起做 Delaunay 四面体化得到邻接关系。每个顶点的 Laplacian 坐标是",
    )
    r.code("L_i = v_i - sum_j w_ij * v_j        # 我，减去我邻居的加权质心")
    r.text(
        "代价让机器人这批点的 <code>L</code> 逼近人体那批点的 <code>L</code>。"
        "<b><code>L</code> 里只有差值</b>：它说的是“手应该在它邻居质心的哪个方向、多远处”，"
        "从来不说“手应该在物体坐标系的哪个位置”。",
    )
    r.text(
        "如果人和机器人形状完全一致，匹配 <code>L</code> 能唯一定位。但 HU_D04 腿占身高 52.8%、"
        "人是 44.6%，<b>不存在任何 q 能让 15 个 L 同时匹配</b>——必有残差。而代价是这些顶点的"
        "<b>等权求和</b>，优化器把残差摊到所有顶点上，摊得总代价最小就行，"
        "<b>没有任何一项说“手的那份必须是 0”</b>。这就是上面那张逐顶点误差表的来历："
        "骨盆偏 5.9–9.6 cm、髋 8.6–12.3、膝 3.3–12.2、手 4.1–14.2，"
        "不是哪里算错，是残差被平均分配了，而且分配方向任意——"
        "所以 floorlamp 的手偏出去 7.6 cm，plasticbox 的手偏进去 6.2 cm。",
    )
    r.text("对照着看，<b>有绝对项的地方就不漂</b>：")
    r.bullets([
        "<b>基座和腿</b>有第 2 项（关节空间 nominal 跟踪），直接规定“这个关节角该是多少”，"
        "所以腿和脚的行为一直可控。",
        "<b>脚底高度</b>：地面下界 <code>Jz·dq ≥ z_floor − p_z − tol</code> 约束的是"
        "<b>绝对高度</b>，13 个物体的穿透全部精确停在 −0.50 cm。"
        "而上游想解决同一问题的非穿透约束是<b>增量式</b>的（<code>J·dq ≥ −phi − tol</code>，"
        "只要求“这一步在改善”），线性化残差会累积，所以完全做不到。",
        "<b>手臂和手</b>：一个绝对项都没有。所以它漂。",
    ])
    r.text(
        "打个比方：像让人临摹一幅画，规则是“每一笔相对旁边几笔的方向和长度都要一样”，"
        "但从不说任何一笔该画在纸的哪个位置。两张纸尺寸还不一样，"
        "于是形状对得上、位置整体偏，偏多少偏哪边都随机。"
        "物体采样点是唯一的“共享参照”（人和机器人的网格用同一批物体点），确实起锚定作用——"
        "但 floorlamp 抓握处 10 cm 内只有 4 个点，锚得很松。"
        "这也是提高采样密度能帮上一点、但帮不了太多的原因。",
    )
    r.text("要补的绝对项长这样：", muted=True)
    r.code(
        "w_hand * ‖ p_hand(q) + J_hand @ dqa - p_wrist_human_in_object ‖^2\n\n"
        "# p_wrist_human_in_object 就是 retarget_motion 里已经算好的\n"
        "# human_mapped_joints_in_object 的 L_Wrist / R_Wrist 两行。\n"
        "# 需要从 retarget_motion 传到 iterate 再传到 solve_single_iteration\n"
        "# (现在只传了 target_laplacian)。代价是牺牲一部分整体形状保真度。"
    )

    r.section("结论与下一步")
    r.findings([
        {"title": "地面穿透", "status": "fixed",
         "detail": "13/13 物体的脚底接触点都不再低于 −0.50 cm（=约束容差），"
                   "抬脚和水平移动都没有被限制。配置：<code>--retargeter.foot-lock.enable "
                   "--retargeter.foot-lock.z-floor 0.0</code>，不给 windows。"},
        {"title": "踝抖动", "status": "partial",
         "detail": "largebox 51.8 → 29.4 mrad。但逐物体看，floorlamp 45.6、tripod 43.6、"
                   "monitor 43.5 仍偏高，woodchair 17.0、smallbox 13.9 已经很干净。"
                   "高的那几个都是细长物体，人的上肢姿态对机器人来说接近奇异位形，"
                   "剩下的抖动来自上肢带动的整体姿态调整，不是脚本身。"},
        {"title": "手够不到物体", "status": "open",
         "detail": "见上一节：3.5–11.9 cm 是人自己手腕的基线（映射目标是手腕不是手掌），"
                   "再叠一个平均 |3.43| cm、符号随机的形状匹配残差。"
                   "两个可以分别解决——手掌级目标靠合入新 zip 的手部几何，"
                   "残差靠给上半身加绝对位置项。"},
        {"title": "largetable 需要放宽容差", "status": "open",
         "detail": "1 mm 下第 5 帧不可行，5 cm 才跑通，代价是脚网格陷入 −3.07 cm。"
                   "批处理已经是两遍（先 1 mm，失败的再 5 cm），但更干净的做法是只对地面"
                   "放宽、对被搬物体保持 1 mm。姿态本身没问题——见上面的人体对照。"},
        {"title": "largetable 的弯腰姿态", "status": "pass",
         "detail": "看单条视频像是解坏了，人体对照显示原始动作就是弯腰撑桌，属于忠实复现。"
                   "这条不用改。"},
    ])
    r.section("怎么复现")
    r.code(
        "# 单条序列，固定下来的配置\n"
        "python examples/robot_retarget.py \\\n"
        "    --data-path data/omomo_source --task-type object_interaction \\\n"
        "    --task-name sub3_largebox_003 --data-format smplh --robot hu_d04 \\\n"
        "    --task-config.object-name largebox --save-dir <out> \\\n"
        "    --retargeter.foot-lock.enable --retargeter.foot-lock.z-floor 0.0\n\n"
        "# 测量\n"
        "python scripts/traj_metrics.py --object largebox --npz <out>/xxx_original.npz\n\n"
        "# 渲染（整体 / 脚部带接触点标记 / 手部 / 多条并排对照）\n"
        "python scripts/render_traj.py --npz a.npz --object largebox --out a.mp4\n"
        "python scripts/render_traj.py --npz a.npz --object largebox --view feet \\\n"
        "    --foot-markers --out feet.mp4\n"
        "python scripts/render_traj.py --npz old.npz --npz new.npz --object largebox \\\n"
        "    --label before --label after --view feet --foot-markers --out cmp.mp4\n\n"
        "# 人体 vs 机器人\n"
        "python scripts/render_smpl.py --seq sub3_largebox_003 --out human.mp4\n"
        "python scripts/stack_videos.py --in human.mp4 --label human \\\n"
        "    --in robot.mp4 --label HU_D04 --out pair.mp4\n\n"
        "# 这一页\n"
        "python scripts/report_gallery.py --gallery <dir with mp4/ and metrics_all.json>"
    )

    path = r.write(args.out)
    write_index(OUT)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB")
    print("videos ->", vids, f"{sum(os.path.getsize(f) for f in glob.glob(vids + '/*.mp4'))/1e6:.1f} MB")


if __name__ == "__main__":
    main()
