"""Build the current HU_D04 retargeting evaluation report into openResults/.

Counts are read off disk every run so the report never claims more data than exists.
Measured quantities are the ones taken during the session that produced them; each one
names the sequence it came from so it can be re-measured.

    python scripts/report_hu_d04.py
"""

import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import Report, write_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "openResults/reports/archive")
FIG = "/home/limx/.claude/jobs/8f2b9d25/tmp"      # session figures
VID = os.path.join(ROOT, "results/videos")
ASSETS = os.path.join(OUT, "assets")

SRC_TOTAL = {  # sequences available per object in the OMOMO source
    "largebox": 329, "woodchair": 442, "whitechair": 449, "tripod": 459,
    "smalltable": 355, "clothesstand": 344, "floorlamp": 336, "largetable": 334,
    "suitcase": 332, "trashcan": 319, "plasticbox": 304, "smallbox": 243, "monitor": 175,
}


def counts(root):
    out = {}
    if not os.path.isdir(root):
        return out
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p) or d == "logs":
            continue
        n = len(glob.glob(os.path.join(p, "*.npz")))
        if n:
            out[d] = n
    return out


def variants(path):
    kinds = {}
    for f in glob.glob(os.path.join(path, "*.npz")):
        m = re.search(r"_(original|rot_[01]|trans_[012])\.npz$", f)
        kinds[m.group(1) if m else "other"] = kinds.get(m.group(1) if m else "other", 0) + 1
    return kinds


def main():
    good = counts(os.path.join(ROOT, "data/hu_d04_retargeted"))
    bad = counts(os.path.join(ROOT, "data/hu_d04_retargeted_WRONG_OBJECT_SCALE"))
    src = len(glob.glob(os.path.join(ROOT, "data/omomo_source/*.pt")))
    lb = variants(os.path.join(ROOT, "data/hu_d04_retargeted/largebox"))

    r = Report(
        "HU_D04 retargeting evaluation",
        "把 OmniRetarget/holosoma 的人-物交互 retargeting 从 Unitree G1 移植到 LimX HU_D04，"
        "并把 CoarseNet 训练链路改为按机器人配置驱动。",
    )

    r.section("总览")
    r.cards([
        ("有效轨迹", sum(good.values()), f"{len(good)} 种物体"),
        ("largebox", good.get("largebox", 0), f"原始 {lb.get('original', 0)} + 增广 {sum(v for k, v in lb.items() if k != 'original')}"),
        ("源序列", src, "OMOMO, 13 种物体"),
        ("已作废", sum(bad.values()), "物体网格尺度错误"),
        ("对照基准", "1826", "已发布 G1 数据集"),
    ])
    r.text(
        "largebox 是 CoarseNet 移植针对的物体，数据可用。其余 12 种物体因为我取错了网格目录"
        "（尺度错误）已全部作废，正确尺度的网格和场景已重建，重跑驱动在排队。",
    )

    r.section("移植验证")
    r.text("G1 原有路径保持默认，未受影响；HU_D04 通过 <code>R2SR_ROBOT=hu_d04</code> 切换。")
    r.table(
        ["检查项", "G1（回归）", "HU_D04", "说明"],
        [
            ["check_fk_vs_mujoco", "ALL PASS", "ALL PASS", "34 个 body，位置误差 max 7e-4 mm"],
            ["check_repr 往返", "PASS", "PASS", "REPR_DIM 339 → 361，无损"],
            ["preprocess_omomo", "—", "PASS", "3 条全保留，367 帧，接触率 38%/35%"],
            ["dataset 统计量", "—", "PASS", "21 窗口"],
            ["train_coarsenet", "—", "PASS", "11.0M 参数，loss 0.226 → 0.105"],
            ["sample + render", "—", "PASS", "60 帧 mp4"],
        ],
        status_cols=(1, 2),
    )
    r.table(
        ["量", "G1", "HU_D04", "来源"],
        [
            ["NUM_JOINTS", "29", "31", "多头部 yaw/pitch"],
            ["NUM_BODIES", "30", "32", "根 + 每个 DoF 的子连杆"],
            ["REPR_DIM", "339", "361", "由关节/body 数推导"],
            ["QPOS_OBJ", "36:43", "38:45", "同上"],
            ["scene nq", "43", "45", "7 基座 + 关节 + 7 物体"],
        ],
        num_cols=(1, 2),
    )

    r.section("根因分析：物体网格尺度")
    r.text(
        "12 种物体的第一轮全部作废。我从 <code>data/omomo_source/captured_objects/</code> 取网格，"
        "那里的网格拓扑正确但<b>不是米制</b>。求解器不会报错，它只是在解一个尺寸完全不同的物体。",
    )
    r.table(
        ["物体", "captured_objects（错）", "eden_omomo objects/（对）", "holosoma 自带"],
        [
            ["largebox", "1.349 × 1.313 × 1.168 m", "0.471 × 0.459 × 0.408 m", "0.471 × 0.459 × 0.408 m"],
            ["plasticbox", "22.01 × 11.03 × 15.28 m", "0.555 × 0.278 × 0.385 m", "—"],
            ["woodchair", "25.71 × 25.08 × 35.31 m", "0.640 × 0.625 × 0.879 m", "—"],
        ],
        highlight=(1, 2),
    )
    r.table(
        ["物体", "错尺度下的目标代价", "相对 largebox", "修正后代价", "结果"],
        [
            ["largebox", "0.68 – 0.86", "基准", "—", "未受影响"],
            ["clothesstand", "3.14", "4×", "—", "待重跑"],
            ["monitor", "11.2", "15×", "0.523", "204 帧全完成"],
            ["trashcan", "16 – 19", "25×", "—", "待重跑"],
            ["whitechair", "21.8", "30×", "0.581", "见下节"],
            ["plasticbox", "212", "300×", "—", "待重跑"],
        ],
        num_cols=(1, 3), highlight=(2,),
    )
    r.videos([
        (f"{VID}/hu_d04_monitor_fixed.mp4",
         "<b>monitor 修正后</b>　代价 0.523，204 帧全完成。修正前冒烟 3 条全 infeasible、代价 11.2。"),
        (f"{VID}/hu_d04_woodchair_WRONGSCALE.mp4",
         "<b>woodchair 错尺度对照</b>　椅子悬空倾斜、机器人动作与它完全脱节。轨迹按 25.7 m 的椅子求解，"
         "渲染用的是修正后的 0.64 m 网格，错位一目了然。"),
    ], columns=2)

    r.section("根因分析：机器人与人体的比例失配")
    r.text(
        "whitechair 修正网格后代价降到 0.581 但仍在第 4 帧 infeasible，双脚陷入地面 3.9cm。"
        "追下去发现的不是约束调参问题，而是 <b>HU_D04 的腿比它要跟踪的人体长 11–13.5 cm</b>。",
    )
    r.table(
        ["", "身高", "腿长（髋-膝-踝）", "腿占身高", "偏离人体均值"],
        [
            ["OMOMO 人体（17 受试者）", "1.65 – 1.83 m", "73 – 83 cm", "44.6% ± 0.9%", "—"],
            ["Unitree G1", "1.320 m", "62.1 cm", "47.0%", "+2.4 pt"],
            ["LimX HU_D04", "1.613 m", "85.2 cm", "52.8%", "+8.2 pt"],
        ],
        num_cols=(1, 2, 3, 4), highlight=(2,),
    )
    r.text(
        "<b>OMOMO 的人体比例是正常的</b>——17 个受试者全部落在 43–46%，与人类解剖学典型值 45–47% 吻合。"
        "G1 在 47.0% 紧贴区间上沿，这正是同一套管线在 G1 上顺理成章的原因。HU_D04 在 52.8%，"
        "是长腿短躯干的设计。<code>smpl_scale = robot_height / human_height</code> 只对齐总身高，"
        "不对齐分段比例，多出来的十几厘米必须找地方去。", )
    r.image(f"{FIG}/proportions.png",
            "左：绝对尺度。HU_D04 身高 1.61 m 却有 85 cm 的腿，髋部比 1.78 m 的人还高。"
            "右：17 个受试者的腿长占比，全部在灰带（人类 45–47%）附近，HU_D04 明显在外。",
            copy_to=f"{ASSETS}/proportions.png")

    r.section("四种应对方案的实测对比")
    r.text("同一条序列 <code>sub10_whitechair_000</code>，108 帧。脚底为负表示陷入地面。")
    r.table(
        ["方案", "目标代价", "脚底 z 中位", "脚底最深", "手-物中位", "手-物最近", "基座 z"],
        [
            ["原版（1mm 容差）", "—", "—", "—", "—", "—", "第 4 帧 infeasible"],
            ["穿透容差放到 5cm", "0.453", "−5.1 cm", "−9.2 cm", "10.0 cm", "6.6 cm", "83.7 cm"],
            ["1mm + 关掉脚部吸附", "0.520", "−3.7 cm", "−5.3 cm", "10.0 cm", "6.6 cm", "83.7 cm"],
            ["foot-lock 双边钉死", "0.523", "−0.9 cm", "−1.1 cm", "10.0 cm", "6.7 cm", "84.2 cm"],
            ["<b>单边地面下界（已固定）</b>", "0.524", "—", "<b>−0.5 cm</b>", "—", "—", "—"],
            ["分段缩放（方案1）", "0.364", "+1.6 cm", "+0.4 cm", "20.1 cm", "16.7 cm", "93.9 cm"],
            ["largebox 主线（对照）", "0.68", "−0.5 cm", "−2.4 cm", "1.3 cm", "0.3 cm", "—"],
        ],
        num_cols=(1, 2, 3, 4, 5, 6), highlight=(4,),
    )
    r.text(
        "<b>分段缩放把脚部问题彻底解决</b>（悬空 1.6cm、零穿透、代价最低 0.364），"
        "但手-物距离翻倍到 20.1cm——我只做了刚性抬高、没让上半身弯下去。"
        "而 <code>preprocess_omomo</code> 的接触判据是 2cm，16.7cm 会让整条序列被判为无接触丢弃。",
    )
    r.text(
        "<b>最终固定的是单边地面下界</b>，不是这一节里的双边钉死。双边钉死确实消掉了穿透，"
        "但它同时把脚按在地面上：largebox 上抬脚从 5.8 cm 掉到 0.4 cm、水平滑动翻倍。"
        "改成只保留下界（每帧、只从下面拦住）之后穿透同样消失而步态完好。"
        "13 种物体的完整实测和视频在"
        '<a href="hu_d04_video_gallery.html">另一页</a>。',
    )
    r.videos([
        (f"{VID}/hu_d04_whitechair_nolock.mp4",
         "<b>1mm + 关脚部吸附</b>　脚底 −3.7 cm，全程陷在地面里。手-物 10.0 cm。"),
        (f"{VID}/hu_d04_whitechair_footlock.mp4",
         "<b>foot-lock 双边钉死</b>　脚底 −0.9 cm，落地正常，手-物 10.0 cm 不变。"
         "但抬脚也被一起钉住了，所以最后没有采用这一版。"),
        (f"{VID}/hu_d04_whitechair_segscale.mp4",
         "<b>分段缩放（方案1）</b>　脚底 +1.6 cm 悬空、零穿透、代价最低 0.364，"
         "但整个上半身抬高 10 cm，手离椅子 20.1 cm——够不到了。"),
        (f"{VID}/hu_d04_retarget_sub3_largebox_003.mp4",
         "<b>largebox 主线（对照）</b>　脚底 −0.5 cm、手-物 1.3 cm。这条线不受比例失配的严重影响。"),
    ], columns=2)
    r.text(
        "为什么只有 foot-lock 有效：上游这套约束里，非穿透和脚部吸附都是<b>增量式</b>的"
        "（<code>J·dq ≥ −phi − tol</code>，只要求“这一步改善”），线性化残差会累积；"
        "只有 foot-lock 是对绝对锚点的<b>双边夹紧</b>。这也解释了我先前两个失败的尝试"
        "（四角吸附帧、放松容差）。", muted=True,
    )

    r.section("foot-lock：修好穿透和抖动，但把迈步换成了滑步")
    r.text(
        "同一条 <code>sub3_largebox_003</code>（196 帧），只切换 <code>--retargeter.foot-lock.enable</code> "
        "并把窗口设为全程。前四项指标都变好，后两项变坏——<b>这不是一个可以直接开启的开关</b>。",
    )
    r.table(
        ["指标", "默认", "foot-lock 全程", "判断"],
        [
            ["最深穿透", "−4.8 cm", "−1.1 cm", "改善 4×"],
            ["踝 pitch 抖动", "15.0 mrad", "7.3 mrad", "打平 G1 的 7.0"],
            ["手-物中位", "1.54 cm", "1.51 cm", "不变"],
            ["<b>抬脚最高</b>", "<b>+5.8 cm</b>", "<b>+0.4 cm</b>", "<b>迈步被压掉</b>"],
            ["<b>支撑期滑动累计</b>", "<b>130.7 cm</b>", "<b>213.6 cm</b>", "<b>+63%，变成滑步</b>"],
            ["目标代价", "0.6348", "0.6705", "劣化 6%"],
        ],
        num_cols=(1, 2), highlight=(3, 4),
    )
    r.videos([
        (f"{VID}/hu_d04_largebox_default_feet.mp4",
         "<b>默认 · 脚部特写</b>　能看到抬脚迈步（最高 +5.8 cm，30% 的帧离地超 2 cm），"
         "但落地时有 −4.8 cm 的穿透尖峰。"),
        (f"{VID}/hu_d04_largebox_footlock_feet.mp4",
         "<b>foot-lock · 脚部特写</b>　脚被钉在地面（最高只抬 +0.4 cm），穿透只剩 −1.1 cm，"
         "代价是贴地滑行——支撑期累计滑动从 130.7 涨到 213.6 cm。"),
        (f"{VID}/hu_d04_largebox_default_full.mp4", "<b>默认 · 全身</b>"),
        (f"{VID}/hu_d04_largebox_footlock_full.mp4", "<b>foot-lock · 全身</b>　行进距离相同（1.93 vs 1.95 m）"),
    ], columns=2)
    r.text(
        "滑步正是 OmniRetarget 论文声称要消除的 foot-skating 伪影，所以全程锁定不能用作默认。"
        "分窗口锁定（只锁支撑相）会在窗口起始帧 infeasible：那一刻脚已陷入地下约 4 cm，"
        "锁定要求它一帧内抬到 0 且误差 ±5 mm。放宽容差到 3 cm、把首窗口拉到第 0 帧，都仍然无解——"
        "因为<b>窗口之间不锁的帧里脚会重新下沉</b>，每次重新进入都是一次瞬间跳变的要求。"
        "可行的补法是给窗口外加一条对绝对地面的<b>单边</b>约束"
        "（<code>Jz @ dqa >= (z_floor − 当前脚高) − tol</code>，只有下界），"
        "上游没有这个约束形式，需要在 <code>solve_single_iteration</code> 里增补。", muted=True,
    )

    r.section("已修复的缺陷")
    r.findings([
        {"title": "首帧 QP infeasible（largebox）", "status": "fixed",
         "detail": "地面 geom 名叫 <code>floor</code>，而上游用 <code>\"ground\" in geom_name</code> 筛选碰撞对。"
                   "后果有两个：机器人-地面的配对从未生成，且“物体 vs 地面”的排除规则未触发，"
                   "箱子搁地上那 3mm 穿透变成一条<b>雅可比全零</b>的约束。生成模型时改名为 <code>ground</code>。",
         "evidence": "pair ground <-> largebox  phi=-0.0031  |J|=0.000e+00   →  0 >= 0.002  无解"},
        {"title": "关节限位整体错位一格", "status": "fixed",
         "detail": "上游用「关节是否有名字」识别浮动基座（<code>[(i,n) for i,n in enumerate(names) if n]</code>），"
                   "假定基座是匿名 <code>&lt;freejoint/&gt;</code>。HU_D04 的基座关节有名字，混进可动关节列表，"
                   "<code>left_hip_pitch</code> 拿到基座的 <code>range=\"0 0\"</code> 被钉死在零。生成时改为匿名。"},
        {"title": "脚部吸附完全失效", "status": "fixed",
         "detail": "上游要求 link 名以 <code>l</code>/<code>r</code> 开头且含 <code>left</code>/<code>right</code>；"
                   "HU_D04 的接触帧叫 <code>contact_foot_heel_L</code>，两条都不满足，"
                   "所有吸附约束被静默跳过。改名为 side-first 后，支撑期每帧打滑从 8.6mm 降到 1.3mm。"},
        {"title": "脚掌外翻顶到限位", "status": "fixed",
         "detail": "踝 roll 是交互网格目标函数的<b>零空间方向</b>——把它整个锁死，总代价只涨 5%"
                   "（0.6259 → 0.6581）。目标函数不在乎，求解器就让它漂到 ±25° 限位，脚底倾斜 20.8mm。"
                   "用框架自带的 <code>MANUAL_COST</code> 正则项后，roll 回到 10.0°，脚底倾斜 −0.1mm。"},
        {"title": "手腕限位按位置照搬、冻错了轴", "status": "fixed",
         "detail": "G1 的臂末端顺序是 roll→pitch→yaw，HU_D04 是 yaw→pitch→roll。"
                   "我按 q_a 槽位照搬 G1 的紧限位，把 G1 给 yaw 的 ±0.05 rad 加到了 HU_D04 的 <b>roll</b> 上，"
                   "该关节 92.9% 的帧顶在限位。按轴重新对应 + 加正则项后降到 0%，手-物距离不变。"},
        {"title": "增广路径：并行驱动的变量覆盖", "status": "fixed",
         "detail": "<code>parallel_robot_retarget.py</code> 把 <code>retargeter</code> 同时用作配置和实例，"
                   "增广循环第二轮起把实例传给 <code>build_retargeter_kwargs_from_config()</code>。"
                   "324 条 × 3 个后续变体 = 972 个失败。单条驱动没有循环，所以从未暴露。",
         "evidence": "AttributeError: 'InteractionMeshRetargeter' object has no attribute 'self_collision'"},
        {"title": "增广路径：scipy from_euler 形状规则收紧", "status": "fixed",
         "detail": "<code>R.from_euler(\"z\", rotation_list)</code> 传一维长度 N 数组。"
                   "老版本读作“绕单轴的 N 个旋转”，Cython 重写后按最后一维匹配轴数。"
                   "改成 <code>rotation_list[:, None]</code>。与 <code>SETUP_RTX5090.md</code> 记录的 torch "
                   "语义变化同类——代码没变，是库对它的解读变了。",
         "evidence": "ValueError: Expected last dimension of `angles` to match number of sequence axes specified, got 124."},
        {"title": "碰撞体外露、渲染观感", "status": "fixed",
         "detail": "37 个碰撞几何（胶囊/圆柱/标记球）在 group 0/1，与视觉 mesh 同组渲染成半透明蓝色。"
                   "移到 group 3。另外移植了 G1 场景的视觉配置（棋盘地面、反射、投影阴影、4096 阴影贴图）。"},
    ])

    r.section("未解决")
    r.findings([
        {"title": "手部 mesh 版本不匹配", "status": "open",
         "detail": "<code>HU_D04_01.xml</code> 引用的手部 mesh 在 <code>meshes/HU_D04_01/</code> 中一个都不存在；"
                   "包内现有的属于<b>另一版手</b>（拇指 2 段 vs XML 的 4 段，小指叫 <code>little</code> vs "
                   "<code>pinky</code>）。强行替换后指根悬空 3.8–4.6cm、掌板偏离前臂 82°（G1 为 21°）。"
                   "当前模型手部<b>不绘制任何几何</b>——宁可没有，也不要误导姿态判断。"
                   "接触判据的球半径 0.10 m 是按 G1 橡胶手的实际伸展量<b>标定</b>的，不是测量值。",
         "evidence": "四指第一节 ↔ 手掌  悬空 3.8 – 4.6 cm\n相邻指节之间      空隙 1.9 – 2.4 cm\n掌板主轴与前臂    81.8°（G1: 20.7°）"},
        {"title": "比例失配的彻底解决", "status": "open",
         "detail": "分段缩放需要补一次目标骨架的小 IK（同时锚定脚在地面、手在物体上），"
                   "而不是现在的刚性抬高。代码已在 <code>utils.rescale_limbs_to_robot()</code>，"
                   "默认关闭（<code>R2SR_SEGMENT_SCALE=1</code> 开启）。"},
        {"title": "踝 pitch 高频抖动", "status": "partial",
         "detail": "默认配置下二阶差分中位 14.1–15.0 mrad，G1 为 7.0。<b>开启 foot-lock 后降到 7.3 mrad，"
                   "与 G1 打平</b>——机制是脚在垂直方向缺少绝对约束时会持续微调，踝 pitch 承受了这个。"
                   "但 foot-lock 全程锁定会压掉迈步，所以这个解法要等分窗口锁定可用之后才能采用。"
                   "我先前怀疑的 <code>smooth_weight = 0.2</code> 不等效，不是主因。"},
        {"title": "GPU 硬件故障", "status": "open",
         "detail": "训练期间 RTX 3090 出现 <code>Xid 79: GPU has fallen off the bus</code>，"
                   "驱动判定恢复动作为 OS Reboot。与显存无关（实测占用 1.2 GB / 24 GB），"
                   "与项目代码无关（同路径 200 步正常、压力测试正常）。"
                   "建议重启后 <code>sudo nvidia-smi -pm 1 &amp;&amp; sudo nvidia-smi -pl 300</code> 并检查供电。"},
    ])

    r.section("数据清单")
    rows = [[k, v, SRC_TOTAL.get(k, "—"),
             f"{v / SRC_TOTAL[k] * 100:.0f}%" if k in SRC_TOTAL and k == "largebox" else "—",
             "有效" if k == "largebox" else "有效"]
            for k, v in sorted(good.items(), key=lambda x: -x[1])]
    rows += [[k, v, SRC_TOTAL.get(k, "—"), "—", "invalid"] for k, v in sorted(bad.items(), key=lambda x: -x[1])]
    r.table(["物体", "轨迹数", "源序列", "覆盖", "状态"], rows,
            num_cols=(1, 2, 3), status_cols=(4,))
    r.code(
        "data/omomo_source/                     4421 条 OMOMO 人体源序列（.pt）+ 19 个物体网格\n"
        "data/omomo_objects/objects/            米制物体网格（eden_omomo）\n"
        "data/hu_d04_retargeted/<物体>/         有效轨迹\n"
        "data/hu_d04_retargeted/report.json     逐物体统计\n"
        "data/hu_d04_retargeted_WRONG_OBJECT_SCALE/   已作废，物体网格尺度错误\n"
        "results/videos/                        渲染视频\n"
        "openResults/                           本报告"
    )

    r.section("可复现命令")
    r.code(
        "# 生成 HU_D04 模型（剥手指与并联连杆、修地面命名、隐藏碰撞体、13 个物体场景）\n"
        "python scripts/make_hu_d04_models.py\n"
        "python scripts/make_object_assets.py       # 从 eden_omomo 取米制物体网格\n\n"
        "# 单条 retargeting\n"
        "cd holosoma/src/holosoma_retargeting/holosoma_retargeting\n"
        "python examples/robot_retarget.py --data-path <src> --task-type object_interaction \\\n"
        "    --task-name sub10_largebox_000 --data-format smplh --robot hu_d04 \\\n"
        "    --task-config.object-name largebox --save-dir <out>\n\n"
        "# 批量（断点续跑、逐物体冒烟测试）\n"
        "python scripts/batch_retarget.py --max-workers 20\n"
        "python scripts/batch_retarget.py --objects largebox --augmentation --max-workers 20\n\n"
        "# CoarseNet 链路（R2SR_ROBOT 选择机器人，默认 hu_d04）\n"
        "export R2SR_ROBOT=hu_d04\n"
        "cd hoifhli_release\n"
        "python -m manip.coarsenet.check_fk_vs_mujoco       # 应打印 ALL PASS\n"
        "python -m manip.coarsenet.check_repr               # 应 PASS\n"
        "python -m manip.coarsenet.preprocess_omomo --src <retargeted>/largebox --out ./data/hu_d04_omomo\n"
        "python -m manip.coarsenet.dataset --compute-stats --data-folder ./data/hu_d04_omomo --window 120\n"
        "python -m manip.coarsenet.train_coarsenet --data-folder ./data/hu_d04_omomo --exp-name hu_d04\n\n"
        "# 交互查看（静态位姿，不跑物理）\n"
        "python scripts/show_model.py --model <mjcf> --on-ground\n"
        "python scripts/play_traj.py --npz <traj>.npz --model <scene>.xml\n\n"
        "# 重新生成本报告\n"
        "python scripts/report_hu_d04.py"
    )

    r.section("渲染结果")
    r.videos([
        (f"{VID}/hu_d04_retarget_sub3_largebox_003.mp4",
         "<b>HU_D04 largebox</b>　弯腰接近 → 抓取 → 抱起搬运 → 放下，196 帧 @30fps"),
        (f"{VID}/real_sub10_largebox_000.mp4",
         "<b>G1 真实数据参照</b>　HuggingFace 已发布数据集中的一条，同类动作"),
    ], columns=2)
    r.videos([
        (f"{VID}/hu_d04_whitechair_fixed.mp4", "<b>whitechair 修正网格后</b>　代价 0.581 → 0.453"),
        (f"{VID}/hu_d04_generated_smoke.mp4",
         "<b>CoarseNet 生成样本</b>　HU_D04 训练 600 步的输出，验证生成链路可用（远未收敛）"),
    ], columns=2)
    r.text("以下为静态证据，视频无法体现（零位姿态、手部 mesh 错位）。", muted=True)
    for fn, cap in (
        ("zero_compare.png", "零位姿态对比。上排 HU_D04（三视角 + 左手特写），下排 G1。"
                             "HU_D04 手部只有残端——手部 mesh 版本不匹配，已不绘制。"),
        ("hands_fingers.png", "尝试恢复手指的结果：指节悬空散开 3.8–4.6 cm，证明 mesh 属于另一版手。已撤销。"),
    ):
        r.image(os.path.join(FIG, fn), cap, copy_to=os.path.join(ASSETS, fn))

    path = r.write(os.path.join(OUT, "hu_d04_retargeting.html"))
    idx = write_index(OUT)
    print(f"报告 -> {path}  ({os.path.getsize(path)/1e6:.1f} MB)")
    print(f"索引 -> {idx}")


if __name__ == "__main__":
    main()
