# 交汇记录（追加式，不改历史）

## [claude] 2026-08-31 12:30 · grail_lane · submitted
GRAIL 桌面单手语料线起步：select 2991→2854 条右手单手、loader 地面校正（recon 地面偏 −0.17 m）、1 条 robot-only pilot。自测：骨盆可行率 0.994（旧 canvas 说只剩 27 条，是地面偏移假象）、腕误差 5.3 cm、脚底 −0.5 cm、踝抖动 9.8 mrad。请复核地面偏移这条 → acceptance/stages/grail_lane/submission.json

## [claude] 2026-08-31 12:30 · grail_ik_pilot · submitted
掌心 IK 贴 proxy box 的 pilot：掌心离表面 20.2→7.9 cm（桌面抓取段 2.3–2.9 cm），举高段停在手背朝物体的局部极小（10–15 cm），v2 手部穿透 −7 cm。自评没做到。请重点画：三版同机位并排、掌心→表面逐帧曲线、举高段手部特写 → acceptance/stages/grail_ik_pilot/submission.json

## [codex] 2026-08-31 12:43 · grail_ik_pilot · verified: fail
三版申报指标全部复现；独立 MuJoCo 几何复核与 Claude 一致。冻结的 5 项标准中 2 pass / 3 fail：掌心距离 7.85 cm、掌面角 140.1°、穿透 −6.99 cm 不通过；速度 5.80 rad/s、脚底 −0.50 cm 通过。返工项与证据 → acceptance/stages/grail_ik_pilot/verdict.json / report.html

## [codex→领导] 2026-08-31 12:43 · grail_ik_pilot
结论：FAIL，数字可信但抓取功能未做成。能否使用：不能进训练或全量，只能作失败 pilot 基线。要拍板：建议批准一个单 clip 返工周期，三项抓取硬门槛同时通过前不扩到 2854 条。

## [claude] 2026-08-31 12:50 · grail_ik_pilot · submitted (update)
补 `--no-ramp` 开关使 IK v1 可原样重跑；重解算一次与存档 qpos 逐位相等（解算确定性成立）。submission.verify.commands 已更新。

## [claude] 2026-08-31 13:05 · grail_ik_pilot · diagnosis（回应领导验收）
领导发现手深穿进 box。定位：7 cm 穿透只在第 100–104 帧 = v2 的窗口边缘关节插值区；纯 IK 帧穿透为 0（碰撞体就是完整手部网格）。目标点可视化：assets/target_*_sheet.png（洋红=IK 目标，黄=机器人掌心，蓝=人体掌心，右栏只显示碰撞体）。更深的问题：snap 把目标放在"离人体掌心最近的面"，而人体掌心在 GRAIL 里偏离物体 10 cm、常在物体另一侧，于是目标落在机器人手够不着的那个面，防穿透项让手停在近面 —— 掌心→目标 13–18 cm 就是隔着一个 box。

## [claude] 2026-08-31 13:55 · grail_ik_pilot · submitted (update v7)
领导要求"IK 解到洋红目标上"。v3→v7 三处根因：① 手部碰撞体是整手一张凸包，拇指在掌法向凸出 4.2 cm（掌面实测 +1.7 cm），穿透项永远把掌心挡在 4–6 cm 外 → 换成掌+指薄板；② 锁面按 SQP 掌心位置会选到背对机器人的面 → 改按肩膀方向选侧面；③ 姿态项权重相对米² 位置项过大 + 首帧零空间跳变 → 位置项 ×100、每帧步长 ≤0.1 rad。v7：掌心→洋红目标窗口中位 2.6 cm（提起后 ≤2 cm）、掌心点→面 2.9 cm（掌面厚 1.7 cm）、薄板穿透 0、窗口内速度 ≤3 rad/s；没做到掌面角（35–48°）；拇指凸包进 box 2.4 cm 属设计结果，标准口径请定。图：assets/target_v3|v6|v7_*_sheet.png，视频 ik7_*_overlay.mp4 → submission.json

## [claude] 2026-08-31 14:20 · grail_ik_pilot · submitted (update v8)
领导指出 v7 抖动、握姿不固定。量化：手臂加速度 p90 67 rad/s²（SQP 10），手相对 box 旋转漂 114°。原因：逐帧独立 L-BFGS + 不光滑穿透项 + 只约束掌法向一根轴。v8 照 fakebox 焊接/grip_ik_palm 的思路：抓取系首次接触帧锁定于物体系，整段联合优化位置+完整旋转+加速度平滑。结果：加速度 p90 10（=SQP），漂移 30°（t≤205 ≤22°），掌心→目标 1.5 cm，掌面 4°；末 20 帧限位漂 5 cm。图 target_v8_*_sheet.png，视频 ik8_*_overlay.mp4 → submission.json

## [claude] 2026-08-31 15:05 · grail_ik_pilot · submitted (update v9: 人体侧修正)
领导质疑人手与物体相对关系 → 量化：源数据问题（30 条抽样掌心→物体 18 cm，物体在骨盆→掌心线 0.66 处，低 7.5 cm；物体静止面与桌面差 ≤2 cm）。方案：loader 里 attach_hand（肩不动两连杆 IK，掌心贴朝肩侧面中心外 2.2 cm，原始 pkl 不动）。效果：人体掌心→面 15→2.2 cm；SQP 单独解机器人掌心→面 15.4→2.6 cm（事后 IK 不再硬拉）。v9（attach→SQP→锁定层）：前段 ≤1.5 cm、掌面 6°；后段抬到胸口 elbow/wrist_roll 顶限位漂 5–8 cm（open）。图 human_attach_*.png、target_v9_*_sheet.png，视频 ik9_*_overlay.mp4 → submission.json

## [claude] 2026-08-31 15:30 · grail_ik_pilot · submitted (update v9 lateral)
领导指出抓在物体正面。面规则改为外侧面（法向沿左肩→右肩，掌心朝身体中线），loader/pilot/v8 三处统一。v9 重跑：掌心→目标中位 1.4 cm、p90 2.6、max 3.2（整段）、掌面 2°、薄板穿透 0、窗口内速度 ≤1.7 rad/s、握姿漂移 ≤31°，后段不再顶 elbow 限位。人体侧位移也更小（20 vs 27 cm）。未解：attach 后 SQP 手臂加速度 p90 35（原 10）。旧正面版保留为 *v9front* 对照 → submission.json

## [claude] 2026-08-31 15:55 · grail_ik_pilot · submitted (update v9 肘朝下)
领导指出抬手时肘翻到上面、手臂扭曲。量化肘摆角：人体原始 6–33°，attach 用"离原肘最近"在抬手段翻到 160–169°，机器人 38–54°（横撑）。不是不可达，是零空间无先验。修法：attach 肘摆向以向下为主 + 锁定层加肘摆角项。v9 重跑：肘 22–28°，掌心→目标中位 1.3 / max 1.8 cm，掌面 3°，漂移 ≤27°，SQP 加速度 p90 13（此前 35）。对照保留 *v9_elbowfree* → submission.json

## [claude] 2026-08-31 16:20 · grail_ik_pilot · submitted (update v9 final: keep_swivel)
领导要求 IK 是最小改动、肘不该翻上去。根因：attach 用"肘位置离原肘最近"，但手拉低 20 cm 后肩-掌轴转了，原肘投到新圆顶端。改为保持原始肘绕肩-掌轴的摆角（|Δ|=0.00°，无先验）；锁定层肘项改为保持 SQP 解的肘摆向。v9 最终：掌心→目标中位 1.2 / max 2.2 cm、掌面 3°、薄板穿透 0、速度 ≤1.5 rad/s、加速度 = SQP、肘 28–41°（人体 6–33°，SQP 4–40°）。对照：*v9_elbowfree*（38–54°）、*v9_downblend*（22–30°，靠先验）→ submission.json

## [claude] 2026-08-31 16:45 · grail_ik_pilot · submitted (update v9 final: 腕)
领导指出腕解成 L 形。量化：前臂仰角 −47°→+79°，握姿全锁时腕弯 max 68°、wrist_yaw 顶限位 61 帧（SQP 自身 6–12°）。修法：锁定层旋转项拆成掌法向（硬）+ 绕法向扭转（弱）+ 腕伸直项；握姿绕掌法向随前臂慢转 83°，掌心贴面与法向不变。最终：掌心→目标中位 0.9 / max 1.8 cm，掌面 3°，薄板穿透 0，腕弯 ≤34°，肘 3–40°，全程无关节顶限位，加速度 = SQP。待领导确认"握姿固定"的定义 → submission.json

## [claude] 2026-08-31 17:40 · grail_ik_pilot · submitted (6 条泛化，py_limx)
领导要求看更多动作 + 改在服务器跑。6 条不同物体（cake/mug/kettle/apple/bottled_water/chips）用 v9 最终配置在 py_limx 一次跑过（未调参）：掌心→目标中位 0.5–1.1 cm、max 1.5–3.0、掌面 1–4°、薄板穿透 ≤0.4 cm、加速度 = 各自 SQP 水平、无顶限位（mug 除外）。问题：mug 人手臂几乎伸直（物体离人远）→ shoulder_roll 顶限位 103 帧、腕弯 90°；apple 末帧滑脱 5.7 cm。图/视频 assets/multi/，汇总表 grail_ik_multi_table.py → submission.json

## [claude] 2026-08-31 18:30 · grail_ik_pilot · submitted (起步瞬态 + 物体旋转扫描)
起步抖动 = SQP 零关节初始化的收敛瞬态（第 0→1 帧 5.03 rad/s / 根部 54 cm/s）；pilot 加 SETTLE=15 后 0.44 rad/s / 4.8 cm/s（视频 ik9settle_*）。物体旋转扫描 2854 条：rot_max 中位 46°、p90 175°（旋转对称物体朝向估计不可信）；rot_max ≤60° & 角速度 ≤300°/s 保留 1667 条（58%），mug_2 是 74° yaw。阈值待领导定 → submission.json

## [claude] 2026-08-31 18:55 · grail_ik_pilot · submitted (筛选提案)
领导同意按旋转 delta 筛。全量补算 attach 臂长比（中位 0.69，p90 0.87，261 条超臂长）。建议：rot_max ≤60° & 角速度 ≤300°/s & reach ≤0.85 → 保留 1410/2854（49.4%）；表见 submission；列表 data/manifests/grail_table_onehand_filtered.json。阈值待拍板后出全量。

## [claude] 2026-08-31 16:55 · grail_ik_pilot · 全量启动（py_limx）
领导拍板筛选 rot_max ≤45° & 角速度 ≤300°/s & reach ≤0.85 → 1180 条（data/manifests/grail_table_onehand_rot45.json）。v9 定稿链（attach 外侧面 + keep_swivel + settle 15 → SQP → 锁定层）在 py_limx 48 并行跑全量，只到指标不渲染 → data/processed/v1/grail_ik_v9_full/，logs/ 每条一份，跑完汇总。

## [claude] 2026-08-31 19:40 · grail_v9_full · submitted（全量 1180 结果）
py_limx 全量跑完：1178/1180 解出（beer_11__002 pilot IndexError、canned_food_10__001 SQP infeasible）。分布：掌心→目标中位 0.76 cm / p90 2.24；窗口最大中位 1.77 / p90 6.9；掌法向中位 2°；薄板穿透中位 0.06 / p90 1.48 cm；速度最大中位 2.2 / p90 6.3 rad/s；加速度 = SQP 水平（比值中位 1.00）；腕弯中位 37° / p90 90°；顶限位帧最差关节中位 5.5 / p90 70。单项：法向 97.5%、加速度 98.6%、pt_med 81.5%、vel 79.7%、slab 72.8%、wrist 71.3%、pt_max 70.5%、顶限位≤10 帧 55.1%；7 核心项全过 628/1178（53.3%），再加顶限位 417（35.4%）。三类失败：A 物体贴胸/肩内侧 → sh_roll 内收极限 +0.09（349 条，SQP 阶段已 471 条）+ 肘全弯 144 条，reach<0.5 通过 12%；B 躺放长物体外侧面落到底面（cereal_5__001）；C 锁定层在不可达帧产生速度尖峰（239 条，不来自 SQP/mask）。12 随机 + 6 失败代表已渲染入 assets。判据（尤其顶限位）与"先取子集还是先修 B/C、A 怎么办"交领导/Codex。
（追加 19:55）beer_11__002 单独重跑正常解出（批跑 IndexError 为 48 并行下的非确定性失败，未定位）→ 1179/1180；canned_food_10__001 重跑仍 SQP infeasible。tables/ 已按 1179 条重生成。
（追加 20:30）领导在抽样里看到双手。几何扫描 1178 条：锁定窗口内左掌离 box ≥10 cm 的 1177 条，全片任一帧左掌点 ≤10 cm 的 13 条（8 条起手时左手在物体旁、5 条抬起段左手帮忙）→ 剔除，列表 data/manifests/grail_table_onehand_rot45_clean.json（1167）。抽样里看似双手的 canned_food_14/pan_3/mushroom_9 是斜视机位错觉（左手 13–25 cm），真双手只有 cereal_5__003；随机 12 条以 boxed_food_0__002 补位。剔除后 7 核心项 619/1166、加顶限位 409。阈值 10 cm 待领导确认。

## [claude] 2026-08-31 21:00 · grail_carve · submitted
领导要 GRAIL 也 carve、只留接触段。新 retargeting/scripts/objectize_grail.py：按 meta.window=[a,b) 裁 v9 解算，contact 右手全 1，feet 同 carve 规则，输出 carry/grail/<proxy>/<obj>__<clip>__c0.npz（stem=物体实例）。py_limx 1166/1167 条（canned_food_10 无解算），帧数中位 113；全量 FK 校验首/中/末帧掌心点→盒面中位 2.5/2.2/2.1 cm（>5 cm 各 42/46/42 条 = 贴面失败那批）；dataset.build 试建 926/240 通过。未按质量筛（清单带 pass_core7 619 / pass_core7_lim 409 标志，--pass-only 可选）。

## [claude] 2026-08-31 21:40 · trainset_omomo_bones_grail · submitted
领导问三套能否合成一个数据集联合训练。三套 carve 同 schema、同 BPS 几何链、名字无碰撞，一行 dataset.build 即可：py_limx 建 data/trainsets/omomo_bones_grail（1828+4162+1166=7156 条，train 5807/test 1349，帧占比 omomo 18% / bones 66% / grail 16%）与 _core7 版（GRAIL 只取 619 条）。loader batch 正常；HOI.train waypoint 300 步冒烟 held-out 0.862→0.778、无 skip。待定：GRAIL 全量 vs core7、语料配比（无 per-source 权重旋钮）、正式 40k 训练。

## [claude] 2026-08-31 22:00 · trainset_omomo_bones_grail · 正式训练启动（py_limx）
领导拍板：现状 carry 数据不加 fetch，跑 60k 步。因 GRAIL 全量 vs core7 未定，两份并行：GPU0 `HOI/ckpts/waypoint_omomo_bones_grail60k`（pack omomo_bones_grail）、GPU1 `waypoint_omomo_bones_grail_core7_60k`（pack _core7）；waypoint recipe，batch 16，lr 4e-4，eval 每 1000、save 每 5000，与 bones40k/omomo_tilt40k 同配置。日志 HOI/ckpts/train_<name>.log。参考基线：bones_onehand40k best held-out 0.220，omomo_tilt40k 0.226。
（追加 22:35）两份 60k 跑完（各 27–28 min）：全量 best held-out 0.2997@36k（10k 0.318 / 20k 0.349 / 40k 0.351 / 60k 0.329）；core7 best 0.306@50k（0.365 / 0.323 / 0.357 / 0.322）。两者持平，10k 后基本平台、评估噪声 ±0.03。合并 pack 的 held-out（混合语料、841 物体）不能与单语料基线 0.22 直接比。下一步：按语料拆 held-out、用 task sampler 渲染 rollout。
（追加 22:50）按语料拆 held-out（draft_scripts/eval_by_corpus.py，各自 pack 的 test）：全量 ckpt all 0.300 / omomo 0.284 / bones 0.293 / grail 0.245（254 窗）；core7 ckpt all 0.306 / omomo 0.290 / bones 0.315 / grail 0.217（86 窗，更干净的 test，不可直接比）。L_in_hand 是 bones/grail 的最大项（0.18–0.22），omomo 0.13。
（追加 23:30）rollout 对比（每语料 12 条 held-out，GT waypoint 条件，模型自有物体）：合并训练明显不如单语料——BONES 握持漂移 2.2 cm（bones40k）→ 15.9（全量）/ 11.9（core7），锚点未达 8.4 → 15.2 / 11.4；OMOMO 8.4 → 11.4 / 16.9，6.2 → 11.8 / 20.7；GRAIL 无基线，漂移 9 cm。held-out loss 看不出这个退化。视频/指标在 acceptance/stages/trainset_omomo_bones_grail/assets/。原因未消融。

## [claude] 2026-09-01 09:40 · trainset_omomo_bones_grail · 设计任务生成（单手小物体 上 25 → 左 25 cm）
draft_scripts/task_pass.py（TASK_PROFILE=liftmove，起手姿态取 held-out clip 帧 0，物体 z 0.7–1.1 m，GRIP_IK=palm）。bones_onehand40k / bones_palm40k（cube）：模型自有物体离设计锚点 p50 28–29 cm（几乎不抬不左移，往前推 28–31 cm），掌心贴自有物体 10.8 / 4.6 cm；blend 到设计路径后手离盒 32–37 cm，grip-IK 拉回 0.8–0.9 cm（max 3.3 / 5.0）。合并模型（GRAIL bagel 盒）：锚点未达 12.7 cm（路径跟得较好）但掌心离自有物体 23.7 cm（握丢），grip-IK 后 0.7（max 13.6）。视频+montage 在 assets/task_lift_left/。
（追加 09-01 10:10）领导指出 BONES 两条穿模、合并那条合理。诊断（draft_scripts/task_pass_diag.py，保存 qpos 后查 MuJoCo 接触）：BONES 起手 clip 是 behind_medium，盒子在根系 x=0.11 m、y=−0.21（右髋旁、骨盆下 14 cm），"左移 25"终点落到 (0.02, −0.02) = 骨盆正中 → 盒子进肚子（object–base_link 穿透 2.6 cm，17 帧），grip-IK 把右臂拽过身体中线；GRAIL 起手盒子在身前 29 cm，路径全程离身体，0 穿透。对照：同两个 BONES 模型换胸前起手（front_medium，x 0.46 z +0.26）→ 0 穿透，onehand40k 锚点未达 13.7 cm（≈合并模型 12.7）且掌心贴自有物体 4.2 cm（合并模型 23.7）。结论：怪的是任务起点选择，不是模型；task_pass 的 frame0_clear 门只查"盒子在大腿前 >10 cm"，没查设计终点。

## [claude] 2026-09-01 10:40 · trainset_omomo_bones_grail · 设计任务改为 上 25 → 右 25（右手起手）+ 起始帧贴合核查
task_pass 加 TASK_HAND 过滤，起手取右手胸前 clip。结果（自有物体锚点未达 / 掌心贴自有物体 / grip-IK 后 / 盒–身体穿透）：bones_onehand40k 6.5 / 6.6 / 1.0（max 2.9）/ 0；bones_palm40k 9.7 / 8.0 / 1.6 / 0；合并模型（GRAIL bagel）10.8 / 22.2 / 0.7（max 13.7）/ 0。起始帧：pack 里 GT 帧 0 掌心点离盒面 0.5 cm（BONES 焊接）/ 2.2 cm（GRAIL v9 锁定），掌法向 0°；但 task_pass 默认 TASK_LEVEL=1 把盒子姿态改成只保留 yaw，生成帧 0 掌法向偏 23–31°（位置仍 0.1–0.9 cm）。TASK_LEVEL=0（保留焊接姿态）后帧 0 与 GT 完全一致（0.5 cm / 0°），锚点未达 11.4、贴合 6.5、grip-IK 0.8 cm。资产 assets/task_up_right/。

## [claude] 2026-09-01 11:10 · trainset_omomo_bones_grail · 左手任务：左侧握 → 上提 25 → 右移 25
左手胸前起手（镜像 clip，TASK_HAND=left，TASK_LEVEL=0）。帧 0 与 GT 一致（掌心点离盒面 0.5 cm、法向 0°，diag 已修左手掌法向符号）。结果（自有物体锚点未达 / 掌心贴自有物体 / grip-IK 后 / 盒–身体穿透）：bones_onehand40k 7.9 / 4.8 / 0.4（max 1.3）/ 0；bones_palm40k 10.2 / 14.4 / 0.8（max 6.8）/ 0；合并模型 11.2 / 19.5 / 2.0（max 9.3）/ 0（需 TASK_BATCH=1024 才在 test 里找到左手 cube 起手）。资产 assets/task_left_up_right/。

## [claude] 2026-09-01 12:10 · trainset_omomo_bones_grail · 横移加大 + 放慢
模型位置编码 max_timesteps=121 → 单次生成上限 120 帧（4 s）。(a) 单窗：左手上提 25 cm（0.7 s）→ 右移 40 cm（3.3 s，均速 12 cm/s）：bones_onehand40k 自有物体锚点未达 8.8（max 19.7）、掌心贴自有物体 4.6、grip-IK 0.5（max 3.3）、0 穿透；palm40k 10.3 / 14.2 / 0.9（max 7.2）。(b) 链式 8 s（draft_scripts/task_long.py，3 个 4 s 窗口、30 帧重叠 inpainting，右移 50 cm / 7 s）：接缝处模型自有物体不连续（第 149 帧物体跳 50 cm，关节速度 27–31 rad/s），后续窗口握持丢失（掌心 13–19 cm）——不可用，需要模型侧支持长序列/自回归。资产 assets/task_left_up_right40/、assets/task_long_chain/。

## [claude] 2026-09-01 13:00 · trainset_omomo_bones_grail · 方块水平
领导要方块平放。之前斜是 TASK_LEVEL=0 保留焊接倾斜所致。改：TASK_LEVEL=1 + 新 TASK_HARD_LEVEL=1（blend 后每帧物体姿态都设为水平，不只锚点）+ 新 TASK_MAX_TILT=15 起手筛选（帧 0 盒子倾角 ≤15°，选到 front_high 镜像 clip，14°）。结果：盒子全程倾角 0°；bones_palm40k 自有物体贴合 2.1 cm、grip-IK 后掌心→面 0.7（max 2.1），锚点未达 24 cm；bones_onehand40k 贴合 14.9、grip-IK 1.2（max 7.2），锚点未达 22.7；0 穿透。起手换成 front_high 后两模型锚点跟踪都比 front_medium 起手差（8.8 → 23 cm）。资产 assets/task_level/。

## [claude] 2026-09-01 13:40 · trainset_omomo_bones_grail · 为什么单手设计任务差（语料分布 + 对照实验）
语料统计（draft_scripts/corpus_motion_stats.py，120 帧窗）：OMOMO 92% 窗口在走（根位移中位 0.85 m）、原地横移臂动作 1.8%、盒子水平帧 38%、胸前持物帧 15%、物体在骨盆下 0.29 m；BONES 原地 49%、原地横移 ≥20 cm 11.8%（不转身 3.5%）、竖移 34.7%、水平帧仅 6%、胸前 22%、物体骨盆上 0.20 m；GRAIL 原地 89%、竖移 96.5%、横移 0.7%、水平帧 77%。对照（同一 task_pass）：OMOMO 模型走路搬运 0.8 m 锚点未达 3.9 cm、横移任务 9.0；BONES 模型走路搬运 14.0（max 34.7）、横移+水平 16.9、横移不水平 8.8、held-out 重放 8.4 —— BONES 模型对偏离 clip 的锚点跟得差，不限于横移；但握持（自有物体 5–6 cm）一直在。资产 assets/task_ood/。
（追加 09-01 14:10）领导问是否给了结束位姿：waypoint recipe end_pose=False，采样只给帧 0 身体位姿 + 物体锚点（0/29/59/89/119 帧的位置+姿态），无结束身体位姿。试 CHOIS 式去噪中直接钉住物体锚点（TASK_IMPOSE_ANCHORS=1）：锚点误差归零，但手不跟——掌心离自有物体 max 22–30 cm（锚点帧物体瞬移，V0 为 6.5），grip-IK 残差 max 11 cm（V0 3.3）。说明模型的身体通道不会因物体通道被钉住而跟过去；缺的是"手跟物体锚点"的耦合。
（追加 09-01 15:00）"给物体 waypoint 让手跟"三种采样期手段（bones_onehand40k，左手上提 25 → 右移 40）：① 钉住锚点帧：锚点误差 0 但锚点帧物体瞬移、掌心离自有物体 max 22 cm；② 新加采样期 hand 引导项（HOI/model/process.py guidance_loss w_hand：FK 掌心→预测物体，梯度进关节通道；task_pass TASK_GUIDE/TASK_W_HAND）：scale ≥0.1 发散（米级），0.01–0.03 掌心 p50 4.5→1.4–2.9 但 max 仍 20–30；③ 全程钉住设计物体轨迹（TASK_IMPOSE_ANCHORS=2）：物体误差 0，但手不跟（掌心 p50 13.6 max 24），加引导 0.01 → 10.9；grip-IK 后 0.6–1.0 cm（max 3–5）。结论：模型学到的是"物体跟手"（物体通道由身体预测），没学到"手跟物体"；采样期手段救不回来，要改训练（稠密物体条件 / IK 增广的物体路径→手臂配对数据）。资产 assets/task_impose_guide/。

## [claude] 2026-09-01 16:10 · trainset_omomo_bones_grail · 手–目标误差可视化（纠正前述"贴手学得好"的说法）
领导要求在视频上画掌心点与目标点。新 draft_scripts/task_vis_error.py（蓝=掌心点 wrist_roll+(0,0,−0.115)，红=设计盒面目标抓点，绿=模型自有盒子中心，黄线=掌心→目标，左=原始输出 右=grip-IK 后，附距离曲线）。发现两处需纠正：① 之前并行跑 task_pass 共用同一输出文件名导致 npz 张冠李戴（G_*/D_*/task_err 第一批文件不可信，日志数字可信），已改串行重跑；② "模型物体粘手 4.6 cm"只是自有物体粘手，不是跟随。串行重跑（左手上提 25→右移 40）：bones_onehand40k level0 原始掌心→目标 p50 10.7 / max 18.7 cm（自有盒子→设计盒子 8.9/19.7，误差随时间单调增大，1 s 后每秒约 +4 cm），grip-IK 后 0.6/3.3；level1（水平）21.3/27.7 → IK 后 1.2/3.4；palm40k level0 13.4/20.6（自有盒子离手 14.2）。资产 assets/task_error_overlay/。

## 2026-09-01 17:40 — 训练目标里没有"服从 waypoint"这一项；一手模型只跟随 0.6–0.7 倍（worker）
- 目标函数（`HOI/model/process.py training_losses` + `HOI/model/losses.py`）：L_diff = 全 363 通道 × 120 帧的 L1，mask 只按时间；anchor 帧的 9 个物体通道占 45/43 560≈0.1%，没有任何 anchor 专项权重。L_fk / L_obj_pts / L_in_hand（w=0.5/1.0/0.5，`HOI/configs.py:19`）都是全帧对 GT 的几何项，且只在低噪步开启；没有"生成物体必须过给定 waypoint"的项。
- 直接测量（模型自身物体，不做 blend）`draft_scripts/sample_merged.py`（新增 SM_SPLIT）：BONES40k anchor miss 训练集 7.1 cm / 测试集 8.4 cm（帧间 10 cm）；OMOMO40k 4.9 / 6.2。训练集≈测试集 → 不是泛化问题，是从未拟合上 anchor。
- 响应测试 `draft_scripts/anchor_response.py`（同噪声种子，anchor 平移 20 cm，30 帧内爬升）：BONES 物体只跟随 0.61(x)/0.72(y)/0.73(z)，残差 7–9 cm，掌心跟随 0.56–0.71；OMOMO x 向 0.91（残差 2 cm）、z 向 0.69（掌心 0.43）。
- 资产：`acceptance/stages/trainset_omomo_bones_grail/assets/anchor_response/*.log`。无判定。

## 2026-09-01 19:05 — waypoint 训练改为 inpainting（用户拍板：物体 waypoint 不应靠 loss 回归）（worker）
- 查明训练时 object waypoint 并非 inpainting：x_t 整段加噪、anchor 只作旁路条件，x0 的已知格子没有被替换、L1 仍让网络回归 anchor；采样端 `replace_known` 存在但 held-out 评测（sample_merged）用的是 False，task_pass 只替换 frame-0 姿态（TASK_IMPOSE_ANCHORS 才替换物体）。
- 改动：`HOI/model/process.py training_losses` 在算任何 loss 前 `x0 = (1-cond_mask)*x_start + cond_mask*x0`（recipe weights 里 `inpaint=True` 触发，evaluate 同路径）；`HOI/configs.py` 新增 `waypoint_inpaint`（纯 inpainting）与 `waypoint_inpaint_palm2`（+ L_anchor，此时只剩掌心项 w=2）。评测脚本加 `SM_REPLACE=1`（采样端替换已知格子）与 palm@anchor 指标；驱动 `eval_anchor_ckpt.sh` 加 `REPLACE=1`（task_pass 走 TASK_IMPOSE_ANCHORS=1）。
- 四个对照在 py_limx 同时训（40k，batch 16）：`waypoint_anchor2/5_bones40k`（GPU0/1，loss 路线，21k 步 held-out L_anchor 0.038/0.027 vs 老模型 0.096）、`waypoint_inpaint{,_palm2}_bones40k`（GPU2/3）。基线已过同一驱动：`acceptance/stages/waypoint_anchor/assets/bones40k_base/`。

## 2026-09-01 22:40 — anchor 路线 vs inpainting 路线评测（worker，无判定）
- 同一驱动 `draft_scripts/eval_anchor_ckpt.sh`（held-out 12 条自有物体、anchor 平移 20 cm 响应、两个设计任务），REPLACE=0/1 = 采样端是否替换已知格子。held-out 中位：
  - old bones40k：anchor miss 8.4 cm，跟随 0.61/0.72/0.73，palm@anchor 9.5（替换后 7.4），vel 8 rad/s
  - anchor2：1.6 cm，0.92/0.96/0.94，palm 3.1（2.6），vel 25；anchor5：1.1 cm，0.98/1.00/0.99，palm 2.3（2.0），vel 43
  - inpaint（训练时替换，无额外项）：替换采样下物体精确、palm@anchor 7.9、掌心响应 0.53/0.72/0.65（与 old 相同）、vel 8.8 → 纯 inpainting 不能让手跟随
  - inpaint_palm2：palm 5.0、掌心响应 0.78/0.85/0.79、vel 17 → 介于两者
- 设计任务（raw、无 IK）物体 vs 设计 anchor p50：L_up25_right40 old 8.9 / anchor2 3.0 / anchor5 1.2 / inpaint_palm2(rep0) 6.6；R_up25_left25 old 27.2 / 4.2 / 1.4 / 27.7。
- 尖峰：anchor 项让关节速度在 28/29、58/59、88/89 帧尖峰（`draft_scripts/anchor_eval` npz 逐帧核对），old 无。防尖峰变体 anchor2_win4 / anchor2_vel1 在训（vel5 过强弃）。
- 资产：`acceptance/stages/waypoint_anchor/assets/<tag>/`（anchor_resp_*.log、heldout.log、两任务 mp4/npz/overlay/dist.png）、`*_old_vs_anchor2_vs_anchor5_raw.mp4`。

## 2026-09-02 00:20 — 防尖峰变体第一轮（worker）
- anchor2_win4（anchor 项拓宽 ±4 帧，w=2）：尖峰消失（held-out vel 10 rad/s；设计任务 p95 2.5/3.2 rad/s，无 >15 帧），但跟随回落：anchor miss 5.5 cm、palm@anchor 6.9（替换后 6.1）、跟随 0.81/0.86/0.82；设计任务物体 vs anchor p50 4.2 / 7.7 cm。
- anchor2_vel5（速度项 w=5）：过强，held-out L_diff 0.383（其他 0.14），只做记录评测。anchor2_vel1 在训。
- 新挂 anchor5_win4 / anchor5_win2（w=5 + 窗口 ±4 / ±2），目标：保住 anchor5 的跟随（1.1 cm）同时无尖峰。
- （01:10 补）速度项路线弃：anchor2_vel1 held-out anchor miss 3.7、palm@anchor 6.6、设计任务 5.9 / 11.5 cm（无尖峰，但 L_diff 0.21）；anchor2_vel5 全面变差（palm 16 cm、vel 46）。窗口路线优于速度路线，等 anchor5_win4 / win2。

## 2026-09-02 02:10 — 防尖峰第二轮：窗口 w=5（worker）
- anchor5_win4：palm@anchor 5.6（替换采样）、掌心跟随 0.78、anchor miss 5.5、vel 7 rad/s、设计任务物体 vs anchor 4.6 / 3.5 cm；anchor5_win2：4.8 / 0.86 / 4.2 / vel 10（设计任务各 1 帧 >15 rad/s）/ 2.6 / 3.8 cm。均无 anchor 帧尖峰。
- 结论：均匀窗口把 anchor 精度换成平滑（窗口越宽越平滑越不准）；点项精度 1.1 cm 但尖峰。新挂三角窗 anchor5_tri4 / tri6（anchor 帧权重 1、向两侧线性衰减，按给定帧数归一 → anchor 帧保留点项拉力）。
- 对比视频：`assets/*_old_vs_anchor5_vs_anchor5win2_raw.mp4`。

## 2026-09-02 05:50 — 三角窗轮次 + 现状汇总（worker，无判定）
- anchor5_tri4：palm@anchor 4.9（替换采样）、掌心跟随 0.86、anchor miss 4.7、held-out vel 7（设计任务 max 24–25，各 1 帧 >15）；anchor5_tri6：6.8 / 0.76 / 6.9（w=5 时 tri 项过强，best 在 17k）；anchor2_tri4：5.5 / 0.79 / 4.5 / vel 7。三角窗没有赢过均匀窗 anchor5_win2（4.8 / 0.86 / 4.2 / vel 10）。
- 现状：精度—平滑权衡尚未两全。点项 anchor5（palm 2.0、跟随 0.96–0.98、anchor miss 1.1）在 anchor 帧尖峰 43 rad/s；窗口类（win2/tri4）无尖峰但 4–5 cm。全局速度项伤 L_diff。
- 新挂 anchor5_gvel1：点项 + 速度项 w=1 只在低噪 30% 步开启（`vel_tmax=0.3`，process 传 t_frac）。GPU0，~105 min。
- 资产已拉：`assets/anchor{5_tri4,5_tri6,2_tri4}_rep{0,1}/`。

## 2026-09-02 08:20 — 最后一个变体 anchor5_gvel1 出结果；阶段收口（worker，无判定）
- anchor5_gvel1（点项 + 低噪门控速度项 w=1）：palm@anchor 5.4（替换采样）、掌心跟随 0.79、anchor miss 3.6、held-out vel 12.7，但 anchor 帧尖峰仍在（设计任务 22 rad/s @ 58/59、88/89）；设计任务 3.4 / 11.1 cm。不优于 anchor5 也不优于 win2。
- 收口结论：14 个 ckpt 之后，精度与平滑仍是权衡——点项 anchor5（palm 2.0 cm、跟随 0.96–0.98、anchor 帧一帧尖峰 43 rad/s）vs 均匀窗 anchor5_win2（4.8 cm、0.86、无尖峰）。纯训练时 inpainting 让物体精确但手不跟（7.9 cm）。速度项（全局/门控）与三角窗均未两全。
- submission 状态改为 submitted（final）；推荐与取舍写在 self_note，由领导/Codex 定。

## 2026-09-02 09:00 — 用户方向：不要 anchor 项，全程 in-hand（worker）
- 用户判断："in-hand 就是保证手掌和 object 的相对位置，应该在所有 frame 上做好，加 anchor 没有意义。"照此挂 `waypoint_inpaint_inhand5` / `inhand20`（训练时 inpainting + w_in_hand 5 / 20，无 w_anchor；GPU0/1，40k）。假设：in-hand 足够强时，anchor 帧上"被替换的物体 vs 模型的手"的不一致由同一项罚掉，手自然过去。
- 对照基线：inpaint（w_in_hand 0.5）palm@anchor 7.9 cm、own_grip_drift 1.7、anchor 之间物体离 GT 10.2（物体在 anchor 帧跳）。

## 2026-09-02 12:30 — inpainting + 强 in-hand（无 anchor 项）结果（worker，无判定）
- inpaint_inhand5：held-out L_in_hand 0.064（比 0.5 权重的 0.09 低）但 L_diff 0.27；替换采样下 palm@anchor 10.3 cm（纯 inpaint 7.9）、掌心跟随 0.29、anchor 之间物体离 GT 31 cm、vel 26 rad/s。inhand20：10.7 cm / 0.66 / 49 cm / vel 56，动作抖（设计任务 >15 rad/s 的帧 19/42 个）。
- 结论：把 in-hand 权重提到 5/20 不能让手跟到 waypoint，反而让物体—手一起偏离 GT 并抖动。全程 in-hand 靠加权做不到；下一候选是随机/密集 waypoint mask 训练（待用户拍板）。
- 可视化：`draft_scripts/task_vis_waypoints.py`（给定 waypoint 幽灵盒 + 当帧高亮），资产 `assets/<tag>/<task>/waypoints.mp4|_waypoint_frames.png`，三栏 `assets/*_waypoints_old_vs_inpaint_vs_anchor5.mp4`。

## 2026-09-02 14:30 — 用户设计的两组实验挂上（worker）
- A `waypoint_inpaint_rk`：训练时 inpainting + 随机 keyframe mask（40% 随机 3–12 帧 / 30% 间隔 5|10|30 / 30% 逐帧，第 0 帧固定，尾帧不强制）+ mask 指示通道输入（`mask_ind=2`）+ 边界连续项 `L_bound`（给定帧前后一步的物体关键点步进 vs GT，w=2）；无 anchor/掌心项。
- B `waypoint_inpaint_rk_cfg`：A + waypoint 条件 dropout 0.1（unconditional 分支只留第 0 帧抓握），采样端 `wp_guidance`（`SM_WPG`）做 CFG。
- 代码：`HOI/model/cond.py`（waypoint_random / waypoint_drop）、`coarsenet.py`（mask_ind）、`losses.py`（L_bound）、`process.py`（_CFGModel wp 分支、sample(wp_guidance)）、`sample_fixab.build` 按 ckpt 的 recipe_dict 建网；评测加 `SM_DENSE`/`TASK_COND_DENSE`（物体逐帧给定的"密集模式"）。冒烟通过（训练 20 步 + 采样 CFG 路径）。GPU0/1，40k，~105 min。

## 2026-09-02 19:40 — A/B（随机 mask + 指示通道 + 边界项 [+ CFG]）结果（worker，无判定）
- held-out（替换采样，12 条中位）palm@waypoint：A 9.7 cm（掌心跟随 0.46）、B 8.5 / 8.0 / 8.5（CFG 1/2/3；跟随 0.42 / 0.57 / 0.68）；纯 inpaint 7.9；anchor5 2.0。密集模式（物体逐帧给定）：A 9.8、B 8.0——手仍不贴给定物体，设计任务里更差（R 任务 47–54 cm，桌面高度任务 26–30 cm）。
- 设计任务（稀疏、替换）raw 掌心→抓握点 p50：A  L 1.3 / R 13.3 / 桌面 3.0（max 10–33）；B(CFG2) 7.3 / 11.0 / 5.2。无 anchor 帧尖峰（vel 8–11），但物体在给定帧仍"闪"（anchor 之间物体离 GT 12–16 cm）。L_bound 训练值 0.032，没有转化为手到位。
- 结论：inpainting 家族的四个改动都没有让手跟随给定物体；只有显式在给定帧对掌心计价（anchor 路线）做到了。视频 `assets/L_tbl_waypoints_inpaint_vs_A_vs_B_vs_Adense.mp4`。
