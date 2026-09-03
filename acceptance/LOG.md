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

## 2026-09-02 21:30 — 纠正："手的位置不在表示里"是错的（worker）
- 表示 v2 的 [84:177] 就是 31 个 body 的世界位置（含腕），[177:363] 是全局旋转，都是模型看见并预测的通道（decode 忽略，仅监督头）；L_fk 又以米制罚 FK 位置（掌心 3×）。
- `draft_scripts/head_consistency.py`（替换采样、给定帧、12 条 held-out）：腕位置头 vs GT / FK(角度) vs GT / 头 vs FK：old 7.7 / 6.5 / 3.4 cm；inpaint 6.8 / 6.5 / 3.1；rk 9.1 / 9.0 / 3.3；anchor5 7.4 / 10.6 / 8.4（掌心准 2 cm，腕绕掌心转了）。
- 结论：位置头和角度是一致的，且位置头本身也不跟给定物体——问题不是表示、不是 FK 缺失，是"物体给定 ⇒ 手到位"这条映射在现有目标权重下学不出来（腕通道 6/363，7 cm ≈ L_diff 0.3%）。

## 2026-09-02 22:10 — 用户拍板：最小改动实验 `waypoint_dense`（worker）
- 物体 9 通道每帧给定（`waypoint_every=1`）+ 训练时替换（inpaint=True）⇒ 物体在 loss 里恒为零、不被预测（L_obj_pts=0.000），模型只生成身体；表示/网络不改。权重 fk 0.5 / in_hand 0.5。GPU0，40k，~105 min，`HOI/ckpts/waypoint_dense_bones40k`。
- 评测口径：DENSE=1（物体逐帧灌入）+ REPLACE=1；看掌心到给定物体的逐帧距离（`palm_ownobj_model_cm`，此时自有物体 = 给定物体）、给定帧掌心误差、设计任务视频。
- （22:40 补）用户要求单手语料合体：py_limx 新建 pack `data/trainsets/bones_grail`（carry/bones 4162 + carry/grail 全量 1166 = 5328 条，train 4269 / test 1059，993 stems），同 recipe `waypoint_dense` 挂 GPU1 → `HOI/ckpts/waypoint_dense_bones_grail40k`。BONES 单独的 dense 在 GPU0 继续，作对照。GRAIL 用的是全量 carve（不是 core7）。

## 2026-09-03 01:10 — `waypoint_dense`（BONES）结果（worker，无判定）
- 物体逐帧给定、不预测；held-out L_in_hand 0.082（各变体最低）。原生模式评测（物体逐帧灌入 + 替换）：掌心离给定物体 held-out 中位 8.7 cm（给定帧 7.2），掌心跟随 0.67；设计任务 raw 掌心→抓握点 p50：L 9.4 / R 53.5 / 桌面 L 17.1 cm（grip-IK 后 0.7 / 4.2 / 1.1）。
- 结论：把物体全给、只靠 in-hand(0.5)+fk(0.5) 带手，手仍不跟（in-distribution 7–9 cm，OOD 任务 17–54 cm）。物体不"闪"（本来就是给定的），但手不在物体上。视频 `assets/dense_bones/<task>/waypoints.mp4`。BONES+GRAIL 版训完后同口径评测。

## 2026-09-03 02:20 — `waypoint_dense`（BONES+GRAIL 合体 pack）结果（worker，无判定）
- held-out（本 pack test，物体逐帧灌入）：掌心离给定物体 bones 9.5 cm（给定帧 8.3，跟随 0.82）、grail 11.2（9.5，跟随 0.59）；L_in_hand 训练值 0.081。设计任务 raw 掌心→抓握点：L 5.2 / 桌面 L 12.9 cm（R 任务在该 pack 的 test 池里没有合格的右手起手 clip，未跑）。
- 与 BONES 单独 dense（8.7 / 7.2；设计 9.4 / 17.1）同一水平：合体没有改变"物体全给、手不跟"的结论。视频 `assets/dense_bg/L_up25_right40_hi/waypoints.mp4`。

## 2026-09-03 03:10 — 用户拍板：删 L_in_hand，改全局手位姿项 `waypoint_dense_hand`（worker）
- 新 `L_hand`（losses.py）：持物手掌心 vs GT 掌心（米）+ 0.3 × 腕旋转矩阵 vs GT（L1/9），逐帧、按 wrist_contact 门控，w=5（5 cm ≈ 0.25 > L_diff）。recipe：物体逐帧给定 + inpaint、fk 0.5、in_hand 0、hand 5。
- BONES（GPU0 → `waypoint_dense_hand_bones40k`）与 BONES+GRAIL（GPU1 → `waypoint_dense_hand_bones_grail40k`）各 40k。1k 步时 L_hand 0.18–0.20（掌心+0.3×旋转），对照 dense 的 L_in_hand 走势。

## 2026-09-03 05:30 — `waypoint_dense_hand`（删 in-hand，全局手位姿项 w5）结果（worker，无判定）
- BONES：掌心离给定物体 held-out 逐帧 8.7 cm（给定帧 6.9），跟随 0.80；设计任务 raw：L 6.1 / 桌面 6.5 / R 17.9（R 任务抖，17 帧 >15 rad/s）。对照 dense（无 hand 项）8.7 / 7.2 / 0.67；9.4 / 17.1 / 53.5。
- BONES+GRAIL：bones 6.7（给定帧 4.9，跟随 0.89）、grail 6.6（给定帧 **2.6**，跟随 0.85）；设计任务 L 4.9 / 桌面 7.6。held-out L_hand 0.050（掌心+0.3×旋转），L_diff 0.151（dense 0.096 → 手项在挤压其他通道）。
- 结论：全局手项有效但 w=5 只到 5–7 cm（grail 上 2.6），未到 anchor5 的 2 cm；合体 pack 优于 BONES 单独。视频 `assets/dense_hand_bg/L_up25_right40_hi/waypoints.mp4`。
- （05:50）用户拍板：全局手项让整个人跟着物体平移（root_err 6→12 cm），**L_hand 注释掉、recipe waypoint_dense_hand 退役**，只保留相对的 L_in_hand。现行 dense recipe：物体逐帧给定 + fk 0.5 + in_hand 0.5。

## 2026-09-03 06:10 — 用户拍板：相对 in-hand 权重 0.5 → 5，recipe `waypoint_dense_ih5`（worker）
- 与 `waypoint_dense` 唯一差别 `w_in_hand=5.0`（物体逐帧给定 + inpaint，fk 0.5，无 anchor/bound/hand 项）。总 loss = L_diff + 0.5·L_fk + 5·L_in_hand。
- BONES（GPU0 → `HOI/ckpts/waypoint_dense_ih5_bones40k`）与 BONES+GRAIL（GPU1 → `waypoint_dense_ih5_bones_grail40k`）各 40k，batch 16 lr 4e-4 aux-warmup 1000。2k 步 L_in_hand 0.20 / 0.17（dense w0.5 同期 ≈0.2）。训完按 dense 同口径评测（DENSE=1 REPLACE=1）。
- （06:40）用户拍板：**以后单手实验只跑 BONES+GRAIL 合体 pack，不再单独跑 BONES**。GPU0 的 bones 单独 ih5 让它跑完但不评测；只评 `waypoint_dense_ih5_bones_grail40k`。

## 2026-09-03 07:20 — 采样端梯度 guidance 加两项：`lock`（手内刚性锁）/ `feet`（双脚钉住）（worker）
- 现有 in-loop guidance 在 `HOI/model/process.py`（`guidance_loss` + `_make_guidance_cond_fn`，DDIM 末 `guide_steps` 步，按项 rms 归一化梯度）；原有项 floor / way / hand（掌心→物体中心）。驱动：`task_pass.py` 环境 `TASK_GUIDE`（尺度，0 关）、`TASK_GUIDE_STEPS`、`TASK_W_WAY`、`TASK_W_HAND`。
- 新增：`w_lock`（物体在持物掌心坐标系里的位置 L1/3 + 相对旋转 R_w^T R_obj L1/9，全帧 vs 第 0 帧给定抓握，与训练 L_in_hand 同量）、`w_feet`（两踝 FK 位置全帧 vs 第 0 帧，米）。`task_pass.py` 新环境 `TASK_W_LOCK` / `TASK_W_FEET`（默认 0）。
- 冒烟 `draft_scripts/smoke_guidance_terms.py`：BONES GT（焊接盒）lock = 0.0000；GRAIL GT lock 0.16–0.24（位置漂移 1–6 cm，其余是相对旋转）——GRAIL carve 的手—物相对位姿本身不刚性，训练 L_in_hand 在 GRAIL 上也到不了 0。两项梯度有限、能传到关节与 root 通道。尚未在设计任务上开过（等用户定 guide 尺度与权重）。

## 2026-09-03 08:10 — `waypoint_dense_ih5` 训完，合体版开评（worker）
- 40k held-out：合体 L_in_hand 0.073 / L_diff 0.205 / L_fk 0.060（best 39750：0.072 / 0.207）；对照 dense w0.5 合体 0.081 / 0.096 / 0.024。in-hand 只降 10%，L_diff 翻倍、L_fk 2.5×。BONES 单独版 0.093 / 0.228（按用户 06:40 决定不评）。
- 评测：`GPU=1 REPLACE=1 DENSE=1 PACK=data/trainsets/bones_grail eval_anchor_ckpt.sh …/model-best.pt dense_ih5_bg` → `draft_scripts/anchor_eval/dense_ih5_bg/`，与 dense_bg / dense_hand_bg 同口径。
- （08:40）结果：held-out 掌心离给定物体逐帧 bones 8.2 / grail 9.5 cm（dense w0.5：9.5 / 11.2；dense_hand：6.7 / 6.6），给定帧 5.1 / 4.9（8.3 / 9.5；4.9 / 2.6），掌心跟随 0.78–0.90。**root_err 14.0 / 14.2 cm**（dense 6.2 / 4.3）——权重 5 的相对锁也让身体跟着物体走，和被否掉的全局手项一样（12.4）。设计任务 raw 掌心→抓握点：L 3.8 cm（dense 5.2 / hand 4.9）、桌面 L 15.2（12.9 / 7.6）；R 任务该 pack 无右手起手 clip，未跑。视频 `assets/dense_ih5_bg/<task>/waypoints.mp4`。

## 2026-09-03 09:30 — 用户拍板：采样端 in-loop 优化（末 10 步）：双脚钉住 + 腰部默认姿态小牵引（worker）
- guidance 新增 `posture` 项（`w_posture`，`posture_joints` 名称前缀默认 waist 三关节）：|q| 均值（rad）逐帧，拉向默认姿态。`task_pass.py` 环境 `TASK_W_POSTURE` / `TASK_POSTURE_JOINTS`。
- 驱动 `draft_scripts/guide_sweep.sh <ckpt> <tag> "<scales>"`（env STEPS=10 W_FEET=1 W_POSTURE=0.3 W_LOCK=0 W_HAND=0 W_WAY=0；DENSE=1 REPLACE=1）→ `draft_scripts/anchor_eval/<tag>/g<scale>/<task>/`。扫 guide 尺度 0 / 0.02 / 0.05 / 0.1，两条左手任务（低位、桌面）。ckpt：ih5 合体（GPU1，`guide_ih5_bg`）与 dense 0.5 合体（GPU2，`guide_dense_bg`）。
- （09:50）用户叫停对照组：只优化最新 ih5，dense 0.5 那组已杀。
- 第一轮（`guide_ih5_bg`，尺度 0/0.02/0.05/0.1）：posture 项几乎不动（腰 |q| 均值 0.42 → 0.40 rad），feet 项桌面任务 8 → 3 cm；掌心误差随尺度变差（低位 3.8 → 10.4，桌面 15.2 → 11.5/13.5/14.5）。**发现 bug**：guidance 末步的修正落在最后一次 imposition 之后，给定的第 0 帧被改了（尺度 0.1 桌面任务腰 pitch −5° → 51°，root 漂 103 cm）。修法：`_make_guidance_cond_fn(gate=)` 用 imposition mask 把修正在给定项上清零。
- 第二轮 `guide_ih5_bg_v2`：修好后 10 步、尺度 0.1 / 0.3 / 1.0（GPU1）。另：低位任务起手 clip 本身腰 pitch 45–64°（弯腰走的 take），posture 拉向 0 与起手姿态相抵，该任务不适合评 posture；桌面任务腰 yaw/roll 16–28° 才是"扭曲"的来源。
- 第二轮（修 gate 后，`guide_ih5_bg_v2`，尺度 0.1/0.3/1.0）：第 0 帧保住了，但 eps 修正路线在 ≥0.3 就炸（root 漂 1–6 m，关节速度 94–136 rad/s，掌心 15–44 cm）；0.1 也不稳（低位任务掌心 3.8 → 7.5）。原因：按整张量 rms 归一化梯度，只落在少数通道的项（feet/posture）每步实际移动是 guide_scale 的数倍，10 步叠加过冲。**这条路线弃用。**
- 改成真正的 in-loop 优化（`guide_mode="opt"`，`_optimise_x0`）：末 10 个 DDIM 步，每步对已 impose 的 x0 做 10 次 Adam（lr 归一化单位），loss 是米/弧度制的 guidance_loss，给定项冻结，优化后的 x0 继续链条。踩过两个坑：`_TrackT` 看到的是原始 timestep（要用 `timestep_map[guide_steps]` 换算）；必须优化 impose 之后的 x0（模型在给定项上的原始预测是垃圾，第 0 帧又是 feet/lock 的参照）。
- 结果 `guide_ih5_bg_opt`（lr 0.005 / 0.02 / 0.05，feet 1 + posture 0.3）桌面任务：踝位移 7.0 → 3.1 → 2.0 cm；腰 |yaw,roll,pitch| 均值 28/17/21° → 26/15/14 → 23/12/4.5°；root 漂 28 → 20 cm；关节速度峰值不变（25 rad/s，1 帧，与无 guidance 相同，未引入抖动）；掌心→抓握点 15.2 → 15.4 → 15.9 cm（不动，手不跟盒子仍是模型问题）。低位任务起手弯腰走，feet 27 → 12、掌心 5.8 → 11.4 变差（与起手动作相抵）。视频 `assets/L_up25_right40{,_hi}_ih5_inloop_opt.mp4`（无 guidance | lr 0.02 | lr 0.05）。

## 2026-09-03 11:20 — 起手姿态候选：用户嫌现在的起手 clip 扭曲，找腰端正的（worker）
- `draft_scripts/find_start_pose.py <pack> <out>`（env SPLIT/HAND/OBJ/STRIDE/ZLO/ZHI/TOPN）：扫 pack 窗口的 0/30/60/90 帧，过 task_pass 同款几何门（root z>0.82、盒在身前 >0.10 m、离轴 >0.16 m、物体高度窗），按 |腰 yaw|+|roll|+|pitch| + 2×root 倾角排序，渲染前 N（正面+侧面）出 `sheet.png` + `candidates.json`（含 qpos）。
- 测试集、左手、fakebox_cube、0.85–1.10 m：424 个候选，前 12 腰都在 ±6° 内、root 倾角 ≤3°（现用起手 `big_heavy_one_hand_put_down_behind_low_R_001__A510` 腰 yaw/roll −16/16°）。站定的：#2 small_light put_down_behind_medium（z 1.05）、#3/#6 medium_big_light front_medium（0.90–0.92）、#9 put_down_behind_high（1.02）；#0/#1/#11 是走路 take（迈步中）。资产 `assets/start_pose/test_tbl/`。待用户挑；接入方式 `TASK_TAKE=<名字子串>`（都是 frame 0）。
- （11:50）用户选 #2（`small_light_one_hand_put_down_behind_medium_R_001__A508_M__w0__c0` @0），要求盒子横平竖直、手对应摆好。`draft_scripts/level_start_pose.py <candidates.json> <rank> <out>`：盒子只保留身体 yaw（倾角 10° → 0°，位置不动），左臂用 `grip_ik_palm` 重解（掌心→盒面中心 2.5 → 0.4 cm，臂关节改动 ≤10°、腕 roll 26°），输出 `pick2_level.png`（前/后 × 正面/侧面/手部特写）与 `pick2_level_qpos.npz`。`task_pass.py` 新环境 `TASK_START_QPOS=<npz>`：用该 qpos 替换起手 clip 的第 0 帧（canonicalize + encode + 对应 obj_ref_rot），clip 只提供 text/bps/hold 标签。资产 `assets/start_pose/`。
- （12:30）`TASK_TAKE` 之前只在第一个 batch 里找（pack 是窗口平铺、几千个窗口），现改为逐 batch 找到为止。验证：#2 clip 原样 vs 用它自己的 qpos 走 `TASK_START_QPOS` 逐位一致（掌心→抓握点 19.4 / 19.4 cm）——注入路径正确。#2 clip 本身在 ih5 上 19.4 cm（比原起手 15.2 更差）；摆平+重解臂后 26.9 cm（IK 后的臂型对模型偏离分布更远）。结论：换起手不改变"手不跟盒子"，得靠采样端优化。
- 用户要求手臂向外打开：`level_start_pose.py` 加 `OPEN/FWD/UP`（盒子在身体坐标系外移/前移/上移，臂随之 IK；面固定为外侧面、掌心向内，不再让 IK 自选最近面——那会在盒子外移后翻到内侧面并把臂扭成 −60°）。`pick2_open0.08` / `pick2_open0.15`（均前移 5 cm）：掌心贴面 0.1–0.2 cm，臂关节改动 ≤17°。待用户选。
- （13:10）用户选外移 15。以 `pick2_open0.15_qpos.npz` 起手跑桌面任务（ih5，dense+replace）：无 guidance 掌心→抓握点 27.7 cm；in-loop 优化 feet+posture 37.4；+lock 31.0——起手臂型离训练分布更远，模型完全不跟。
- 查 in-loop 优化为何 lock 项不收敛（`HOID_GUIDE_DEBUG=1` 打印每步首末迭代）：每个 DDIM 步内 10 次 Adam 把 total 0.78 → 0.45（lock 0.41 → 0.24，feet 0.27 → 0.14），但下一步又从 0.78 起——DDIM 用修正后的 x0 重估 eps，x_{t−1} 里只留下约一成修正，网络下一步的预测把它抹平；最终输出只是最后一步那 10 次迭代的结果。修法：`TASK_GUIDE_WARM=1` 跨步累积修正量（warm start），并试更多内迭代（50）。
- （13:40）结果（open15 起手，ih5，lock 1 + feet 1 + posture 0.3，末 10 步）：50 次冷启动 22.9 cm；10 次 warm 24.9（lock 仍 0.098）；**50 次 warm：掌心→抓握点 p50 0.7 cm、max 9.3，lock 0.007、踝 0.75 cm、腰 |q| 均值 0.041 rad**——手跟上盒子了。终态项：`guidance at the final step`。待核：关节速度/加速度、视频观感（见下）。
- 副作用：warm×50 关节速度峰值 27 rad/s、>15 的帧 10 个（无 guidance 1 个）、加速度 1500 rad/s²（基线 700）；root 漂 39 cm——脚钉住但优化器用劈腿+甩骨盆换手到位。加两项：`w_hold`（髋/膝/踝角度 vs 第 0 帧，`hold_joints` 前缀）、`w_smooth`（关节速度 L1）。`TASK_W_HOLD` / `TASK_W_SMOOTH`。
- （14:00）warm×50 + hold 0.3 + smooth 1：掌心→抓握点 **0.5 / 1.7 cm**，速度峰值 4.2 rad/s、加速度 120（抖动消失），腰 0/3/4°，踝 0.8 cm；root 漂仍 36 cm（待查）。hold 1 + smooth 3：掌心 2.4 / 8.4，root 28。视频 `assets/open15_ih5/warm50_h03_s1/waypoints.mp4`。
- root 漂的来源：两侧髋 roll 各 32°，骨盆右后甩（第 30 帧已 22 cm）——盒子要横穿身前 40 cm，左臂够不到就甩骨盆。加 `w_root`（root xy vs 第 0 帧，米）。root 1 / 3：骨盆钉住（0.7–1.0 cm）但掌心回到 12 cm、腰 roll 36°——**骨盆不动时这个任务超出左臂可达范围**。跑三档看可达性：40 cm 任务 root 0.3；25 cm 任务 root 1；前 20 + 右 25 任务 root 1。
- 可达性（仍含 posture/hold/smooth/root）：右 40 + root 0.3 → 掌心 10.1 cm、root 漂 18；右 25 + root 1 → 13.5 cm（腰 roll 8°）；**前 20 + 右 25 + root 1 → 1.8 / 13.1 cm，root 0.7 cm，腰 2/0/4°**——往前带一点就在可达范围内，横穿身前 40 cm 不在。
- （14:40）**用户拍板：guidance 只留 lock（手贴合）+ feet（脚不滑），去掉腰/hold/smooth/root。** 以此重跑三个几何（右 40 / 右 25 / 前 20 右 25），warm×50。
- 结果（lock 1 + feet 1，其余 0）：掌心→抓握点 右 40：4.4 / 12.0 cm；右 25：5.3 / 11.9；前 20 右 25：**0.5 / 1.3**。但没有别的项压着，优化器把身体扭成任意形状换手到位：髋 yaw 64–84°、腰 roll 23–30°、root 漂 12–22 cm、关节速度峰值 37–46 rad/s（>15 的帧 22–33 个）、加速度 1700–2400——比带 hold+smooth 的版本（4 rad/s、120）抖得多、姿态也差。视频 `assets/open15_ih5_lockfeet_3tasks.mp4`。
- 用户问为何扭腰不转臂。量 lock 项对各通道梯度（g0 结果上）：肩 yaw 1.5e-3、肘 1.5e-3、**腰 pitch 1.2e-3**、肩 pitch 1.1e-3、肩 roll 5e-4、**root 平移 4–5e-4**；**髋/膝/踝 = 0**（不在骨盆→手链上）。所以：腰/骨盆杠杆长、Adam 等步长、无先验 ⇒ 三者一起用；髋 yaw 84° 是 feet 项在补偿骨盆位移。冗余解算无先验的经典问题。
- 加 `TASK_GUIDE_CHANNELS`（只允许优化器改指定关节/root 通道）。只臂 / 臂+腿（root、腰不动）：掌心 21–23 cm——模型自己的躯干在漂（root 25–35 cm、腰 pitch 35–41°），臂够不着。再试：臂+腿+root 通道、root 项钉骨盆、腰通道不给优化器（不加腰 loss 也不让它动腰）。
- 结果：前 20 右 25：掌心 4.0 / 16.7 cm（+smooth：4.8 / 17.1，速度峰值 27→ >15 帧 12→1），root 0.8–1.1 cm；但**腰 pitch 均值 46°**——这是模型自己生成的前弯，优化器不碰腰就留着。右 40：34 cm（骨盆不动够不到）。对照带腰项 0.3 + hold + smooth + root 的同任务：1.8 cm、腰 2/0/4°。取舍交用户：不加腰项 ⇒ 模型自己的弯腰留在结果里。视频 `assets/open15_f20r25_nowaist_vs_waist.mp4`。
- 用户问为何不转腰 yaw 而是怪姿势：训练集腰 std yaw ±7° / roll ±8° / pitch ±19°（几乎没有转体样本，够东西=弯腰）；lock 对腰 pitch 梯度是 yaw 的 3 倍、归一化步长 yaw 每迭代只转 0.3°；任务盒子朝向固定，转体还得手臂反拧。
- 用户要求看 GT 轨迹：`TASK_GT=1` 用 #2 clip 自己的物体轨迹（放下动作，物体走 10 cm）。**GT 动捕本身腰 pitch 均值 34°、峰值 45°**——前弯就是数据里的动作。模型：无 guidance 6.3 / 13.8 cm，+opt（lock+feet+root+smooth，不碰腰）1.8 / 11.2，root 0.5 cm。`task_pass.py` 现在把 clip 窗口的 GT qpos 存进 npz（`gt_q`），`gt_ref/` 用同一渲染器出 GT 视频。视频 `assets/gt_bones_clip2_ref_vs_model.mp4`。
- 用户问能否拿真机遥操作数据（LIMX bag 包，py_limx `data/trainsets/limx_bag_{hold,full}`，同 schema）试一条真实轨迹：能。做了 `limx_bag_hold_bgstats/`（软链 + bones_grail 的 stats_v2.npz，模型的归一化必须用训练时的统计）。选 `pink_cube_to_box-2026_03_26_session_105359_155`（左手、120 帧、物体走 94 cm、脚固定遥操作），同口径跑 GT 路径 无/有 opt + 真机参考渲染。
- 结果：155 号被 frame-0 几何门剔掉（盒在身侧/贴身），落到 `pink_cube_to_box-2026_03_26_session_105359_004`（物体后 26 + 左 39 cm，4 秒）。**真机遥操作：腰 yaw 均值 17°、峰值 27°，pitch 只 8°，root 漂 6 cm——真人是转腰去够的。** 模型（bones_grail 训练，没见过真机数据）：无 guidance 掌心 16.9 / 19.4 cm，腰 pitch 15°；+opt 6.7 / 12.2，root 0.8 cm，但腰 pitch 23°（还是弯腰不转体）。视频 `assets/real_limx_ref_vs_model.mp4`（真机 | 模型 | 模型+opt）。
- （15:30）用户要求真机轨迹只加手贴合：lock 1，其余 0，全通道，warm×50。掌心→抓握点 **0.6 / 1.5 cm**；腰 yaw 均值 14°（真机 17）、pitch 17°（真机 8）、root 漂 28 cm（真机 6）、速度峰值 34 rad/s 1 帧（真机 1.5）。视频 `assets/real_limx_ref_vs_lockonly.mp4`。
- （16:00）用户拍板采样配置：**DDIM 20 步、20 步全部 guidance；项 = lock + feet + smooth（全身丝滑）**，别的不要。改动：`task_pass.py` `TASK_DDIM`（默认 ddim100）；`process.py` guide_steps ≥ 链长时全程 guidance；`smooth` 扩成关节 + root 位置的速度 + 加速度 L1。warm×50、lr 0.05、全通道。
- 结果（真机 004 轨迹）：掌心 **0.4 / 1.6 cm**，踝 0.5 cm；关节速度峰值 34 → **9.9 rad/s**（均值 2.4 → 1.3），加速度 1014 → 297（真机 1.5 / 0.5 / 11）；root 漂仍 26 cm（脚钉住、骨盆探过去），腰 yaw 25° / pitch 22°（真机 17 / 8）。视频 `assets/real_limx_ref_vs_d20_lfs.mp4`。
- （16:30）用户：内迭代改 100、还不够 smooth。iters 100 + smooth 1：峰值 12.5（没变好）；smooth 5：关节速度均值 1.3 → 0.9、加速度均值 46 → 21、root 速度 0.82 → 0.39 m/s，但峰值仍 9.9 rad/s / 295。定位：峰值只在两处——第 0→1 帧（头 pitch 9.9，给定第 0 帧 vs 生成第 1 帧）和第 107–109 帧（髋 pitch 7.4），其余帧只有 2 帧 >5。原因：L1 速度项 = 总变差，对"一帧跳完"和"匀速走完"无差别，压不掉单帧台阶。改 smooth 为平方（速度² + 加速度²，×50），重跑。视频 `assets/real_limx_ref_vs_d20_it100_s5.mp4`。
- 平方项作用在 atan2 角度上炸了：头 pitch 第 10–12 帧 94 rad/s——优化器把 (sin, cos) 对推向零模长，角度翻转。改成在 (sin, cos) 通道 + root 位置上算速度²/加速度²（嵌入空间良态），重跑。
- (sin,cos) 平方版：smooth 5 → 速度均值 0.7、加速度均值 12（真机 6）、>5 rad/s 只剩 1 帧；smooth 20 → 0.6 / 8。但两处新问题：① 第 0→1 帧头 pitch 9.9 rad/s 一直在——真机起手头 pitch 18.9°，模型（训练集头恒 0）第 1 帧起精确输出 0，优化器也不动它，是数据不匹配；② 掌心最差帧在第 1–5 帧（smooth 5：25 cm，smooth 20：41 cm）——给定第 0 帧（真机姿态 root z 0.905）与模型自己的姿态（z 0.94–0.98）不连续，smooth 越强越把这个台阶摊到手上。处理：`TASK_HEAD_ZERO=1` 把起手头置零；lock 权重提到 5 压住起始段。
- 结果（头置零、lock 5、feet 1、100 迭代、DDIM 20 全程）：smooth 5 → 速度峰值 4.2 / 均值 0.7、加速度峰值 104 / 均值 15、掌心最差 10.8 cm（第 1 帧）、root 漂 11 cm；**smooth 20 → 速度峰值 2.3 / 均值 0.6、加速度 33 / 9（真机 1.5 / 0.5、11 / 6）**，掌心 p50 贴面、最差 17.9 cm 只在第 1 帧，root 漂 19 cm，腰 yaw 21° / pitch 9°（真机 17 / 8）。视频 `assets/real_limx_ref_vs_hz_l5_s20.mp4`。
- 用户认可这套框架（"效果不错"），定型记入 memory `inloop-guidance-recipe`。视频与指标都是 `q_raw`（无 post-IK、无 blend）。
- （17:30）同框架换设计轨迹（抬 25 再平移，open15 起手，GRIP_IK=0）：前 20 右 25 → 掌心贴面 p50 −0.1 / max 2.3 cm（第 1 帧）、速度峰值 1.6 / 均值 0.5、加速度 28 / 10；右 40 → max 1.5 cm、1.4 / 0.5、24 / 10——和真机同量级。代价：腰 roll 均值 27° / 33°（侧倾去够）、root 漂 15–16 cm。`task_vis_waypoints.py` 兼容 GRIP_IK=0 的 npz（无 hold_side）。视频 `assets/open15_final_liftmove.mp4`。
- 抬 10：前 20 右 25 → 贴面 max 3.2 cm（第 1 帧）、速度 1.4 / 0.4、加速度 29 / 9、腰 roll 23°、root 漂 22 cm；右 40 → max 1.7、1.4 / 0.4、24 / 9、腰 roll 30°、root 22 cm。视频 `assets/open15_final_lift10.mp4`。
- （18:40）提交 `fcd7fff`。用户问真机 hold 数据能否并入训练：能，同 schema。py_limx 建 `data/trainsets/bones_grail_limx`（BONES 4162 + GRAIL 1166 + LIMX hold 1224 = 6552；train 5246 / test 1306，按 stem 切，180 MB）。

## 2026-09-03 19:10 — 下一版：只给位置 waypoint，旋转交给模型（`waypoint_pos`，worker）
- `build_cond_mask(waypoint_rot=False)`：物体位置在第 0 / 每 30 / 末帧给定，旋转只在第 0 帧给（相对参考恒为单位阵），其余帧旋转由模型预测；训练 inpaint 只替换给定位置。表示不变。loss：L_diff（物体旋转 6 通道 + 非 waypoint 帧位置有梯度）+ 0.5·L_fk + 1.0·L_obj_pts（从恒 0 变有效，旋转的主要监督）+ 0.5·L_in_hand（把预测的旋转和手绑住）。
- 采样端：`task_pass` `TASK_WP_ROT=0`（cond 与 IMPOSE=1 都只灌位置）、`sample_merged`/`anchor_response` `SM_WP_ROT=0`。冒烟：mask 正确（位置 0/29/59/89/末，旋转仅 0），30 步 L_obj_pts 0.20。
- 训练：`HOI/ckpts/waypoint_pos_bgl40k`（GPU0，pack bones_grail_limx，40k，batch 16 lr 4e-4 aux-warmup 1000）。`train.py` 修：held-out 的 cond 也传 `waypoint_rot`（原来只传 waypoint_every/start_pose，会按给旋转评）。10k / 20k / 30k held-out 0.255 / 0.227 / 0.203（L_obj_pts 0.038 / 0.033 / 0.028，L_in_hand 0.116 / 0.110 / 0.093）。
- （21:30）用户："全都换成 cube，再训一份"。`retargeting/scripts/cubify_carve.py`：三个来源的 carve clip 全部用 `fakebox.mount_box` 把 8 cm cube 焊在持物掌心（GRAIL 真实物体位姿、bar 变体一律替换；持物侧 = 腕接触均值高的手）→ `data/processed/carry/cube_all/<src>/fakebox_cube/`；build `data/trainsets/bones_grail_limx_cube`；`waypoint_pos` 在其上训 `HOI/ckpts/waypoint_pos_cube40k`（GPU1）。数据条数不变（6552），物体类从 800+ 收成 1；手—物相对位姿全变同一常数。

## 2026-09-03 23:40 — `waypoint_pos_bgl40k`（只给位置 waypoint）结果（worker）
- 40k held-out 0.196。前两次评测都没跑起来：① 合并 pack 按 stem 重切 split，原先写死的起手 take 不在 test 里（`TASK_TAKE` 直接 SystemExit）——起手本来就被 `TASK_START_QPOS` 覆盖，去掉 `TASK_TAKE` 即可；② `eval_anchor_ckpt.sh` 第 6 行加 `WPROT` 时行内注释把后面的 `IMP/OUT/PACK` 定义吞了（`OUT: unbound variable`），已拆行。in-loop 驱动固化为 `draft_scripts/run_pos_inloop.sh <ckpt> <pack> <tag> <gpu>`（配置同 09-03 定型：ddim20 全程 opt、100 迭代、lock 5 / feet 1 / smooth 20、open15 起手、GRIP_IK=0，`TASK_WP_ROT=0`）。
- 设计轨迹（抬 25，左手，`q_raw`）：无 guidance → 掌心离面 p50 2.1 / max 9.2 cm，速度峰值 6.8、加速度均值 24，**盒子旋转第 8 帧翻 71°（661°/s）**——旋转交给模型后，不加 lock 它会乱转。加 in-loop：前 20 右 25 → 离面 p50 0.0 / max 0.6 cm、速度峰值 1.2 / 均值 0.5、加速度 12 / 5、腰 |yaw roll pitch| 7 / 3 / 24°、root 漂 3.8 cm；右 40 → max 1.1 cm、0.8 / 0.4、13 / 6、腰 9 / 2 / 12°、root 8.5 cm；盒子相对第 0 帧转角 max 9–11°、离水平 max 8–10°。真机参考 1.5 / 0.5、11 / 6。相比给旋转的上一版（open15_final：腰 roll 27–33°、root 漂 15–22 cm），这版腰 roll 只有 2–3°、root 漂 4–9 cm；是否因"旋转不再被硬灌"还是数据合并（多了 LIMX 1224 条站定数据）没有单独拆——用户要求不做对比实验。
- 标准评测（test 12 条/来源，replace=1）：anchor 响应 x/y/z 全 1.00（位置灌入）；无 guidance 的 palm_anchor bones 12.1 / grail 4.9 cm；held-out palm-vs-own-obj bones 5.5 / grail 8.0 cm、grip drift 2.1 / 1.7、root 9.0 / 3.5 cm、关节 9.1 / 5.6°。`R_up25_left25`（右手）没跑：test 首批没有右手 cube clip（GRAIL 右手全是 grailbox_*），不影响。
- 资产 `assets/pos_bgl_inloop/`（三配置 waypoints.mp4 / 关键帧 png / npz / log），三联视频 `assets/pos_bgl_liftmove.mp4`（无 guidance | 前 20 右 25 | 右 40）。cube 版 `waypoint_pos_cube40k` 30k held-out 0.194，训完自动跑同一套评测（`pos_cube_inloop` / `pos_cube`）。

## 2026-09-04 00:30 — 视频里"接触面变了"：是后处理掰的，不是 lock 没锁（worker）
- 用户看 `pos_bgl_liftmove.mp4` 发现手的接触面在变。核查：lock 项位置+旋转都锁，模型输出满足；但 `task_pass` 采样后的 `blend_object` 把物体旋转也拉回设计轨迹的 anchor 值（= 第 0 帧水平姿态）。上一版旋转 waypoint 硬灌时模型输出本就接近它；这版旋转交给模型，盒子跟手一起转，后处理却把盒子掰回第 0 帧，手没动 → 渲染里盒子在掌心里转了 p50 80–90°（位置漂只有 ≤1.4 cm）。之前报的"盒子离水平 ≤10°"是后处理后的数，作废。
- 修：`TASK_WP_ROT=0` 时旋转不再 blend（`TASK_BLEND_ROT=1` 可强制旧行为）；新增 `TASK_BLEND=0` 完全不做后处理；npz 加存 `gen_raw`。位置 blend 在 IMPOSE=1 下本来就是 0.00 cm，所以 `pos_bgl_inloop2` 的输出 = 纯 guidance 输出。`run_pos_inloop.sh` 诊断加"盒子在掌心系的漂移 / 盒子世界姿态"。
- 纯输出（同配置重跑，数值与上条一致，只是盒子按模型自己的旋转渲染）：opt 两组盒子在掌心系漂移 pos ≤1.4 cm / rot ≤1.0°——**刚性锁住了**；但盒子在世界里相对第 0 帧转到 96° / 87°，离水平 p50 23° / 48°、max 53°：不给旋转 waypoint、只锁手时，模型让手（连带盒子）大幅翻转去够位置。无 guidance 组盒子在掌心系漂 11.5 cm / 32°、世界转 117°。三联视频 `assets/pos_bgl_raw_liftmove.mp4`，资产 `assets/pos_bgl_inloop2/`。cube 模型（40k held-out 0.188）两套评测在跑。

## 2026-09-04 01:20 — 用户纠正：物体路径要全程给（一条线），不是每 30 帧采样（worker）
- 用户看纯输出视频："为啥 waypoint 是采样几处，不是全程给？"核对：定型框架用的 `waypoint_dense_ih5` 是 `waypoint_every=1`（物体逐帧给）；我做 `waypoint_pos` 时按 `waypoint` 家族写成 `waypoint_every=30`，理解错了——"只给 waypoint 不给旋转"指的是逐帧位置、旋转交给模型。
- 新 recipe `waypoint_dense_pos`：`waypoint_every=1, waypoint_rot=False`（位置逐帧给+inpaint，旋转只给第 0 帧），权重同 ih5（fk 0.5 / obj_pts 1 / in_hand 5）。采样端补位置-only 的 dense：`task_pass` `TASK_COND_DENSE=1`/`IMPOSE=2` 在 `TASK_WP_ROT=0` 下只灌位置；`sample_merged`/`anchor_response` `SM_DENSE=1` 同理；`run_pos_inloop.sh` 加 `DENSE=1`。两份同时训：`waypoint_dense_pos_bgl40k`（GPU0，bones_grail_limx）、`waypoint_dense_pos_cube40k`（GPU1，全 cube pack），40k batch 16 lr 4e-4。服务器端队列 `draft_scripts/queue_dense_pos.sh` 训完自动跑 in-loop（DENSE=1）+ 标准评测（DENSE=1 WPROT=0）→ `anchor_eval/dpos_{bgl,cube}{,_inloop}/`。
- 顺带记 cube 版稀疏 `waypoint_pos_cube40k`（40k held-out 0.188）纯输出：opt 两组盒子在掌心系漂移 pos ≤3.2 cm / rot ≤1.2°（锁住），盒子离水平 p50 48° / 36°，腰 |yaw roll pitch| 9/1/4°、11/2/6°（腰几乎不弯），root 漂 7–9 cm，速度 1.1–1.2 / 0.3–0.4，加速度 11–12 / 5；held-out 手—自身盒 bones 7.3 / grail 5.8 cm。视频 `assets/pos_cube_raw_liftmove.mp4`，资产 `assets/pos_cube_inloop/`。稀疏版两份到此为止，不再评。
- 踩坑：本地后台 ssh 等待命令有 10 min 上限，且 `pgrep -f` 模式会匹配自己的远端 shell（要用 `[x]yz` 写法）；已杀掉三个残留远端 shell（其中一个会重复启动评测）。

## 2026-09-04 02:30 — `waypoint_dense_pos`（位置逐帧给、旋转交模型）两份结果（worker）
- 40k held-out：合并 pack 0.688、cube 0.532（dense 口径，与稀疏版不可比）。评测四路并行 2 min 跑完，无报错。
- 设计轨迹 in-loop（纯输出，DENSE=1 位置逐帧灌）：
  - 合并 pack：前 20 右 25 → 掌心离面 max 1.9 cm、盒子掌心系漂移 2.3 cm / 0.9°、盒子离水平 p50 16° / max 19°、腰 |yaw roll pitch| 3/8/2°、root 漂 17.8 cm、速度 1.2 / 0.3、加速度 15 / 6；右 40 → 1.8 cm、2.1 cm / 0.8°、15° / 19°、腰 4/8/8°、root 10.3、0.8 / 0.3、12 / 6。无 guidance：速度峰值 12.4、盒子掌心系转 63°。
  - cube：前 20 右 25 → 离面 max 3.2 cm（第 1 帧）、掌心系 4.6 cm / 1.1°、离水平 p50 37° / 39°、腰 5/4/8°、root 15.4、1.2 / 0.4、15 / 6；右 40 → 3.3、3.8 cm / 1.1°、37° / 39°、腰 4/4/18°、root 14.1、1.2 / 0.3、15 / 5。
  - 相比稀疏版：盒子离水平合并 pack 从 p50 23–48° 降到 15–16°（cube 版没降，37°）；root 漂反而从 4–9 cm 涨到 10–18 cm。手锁和丝滑同级。
- 标准评测（DENSE=1 WPROT=0，无 guidance）：palm_anchor 合并 bones 5.2 / grail 2.6 cm，cube 3.9 / 2.6；palm_resp 0.82–0.98；held-out root_err 合并 22.4 / 12.2 cm、cube 16.6 / 6.7，vel_max 24 / 11、22 / 15——逐帧灌位置时无 guidance 的身体抖且漂，靠 in-loop 压住。
- 视频 `assets/dpos_bgl_raw_liftmove.mp4`、`assets/dpos_cube_raw_liftmove.mp4`（已直接发对话），资产 `assets/dpos_{bgl,cube}_inloop/`。

## 2026-09-04 03:50 — 用户判定稀疏版最好；稀疏 cube 模型多轨迹 + 真机 teleop 抽样（worker）
- 用户看逐帧版视频："稀疏版效果最好，全程 waypoint 好抖。"量化：抖在骨盆旋转——逐帧版 in-loop 后骨盆角速度 p50 57–73 °/s、>60 °/s 的帧 51–71 个（稀疏版 p50 14–19、1–2 帧，只有第 0 帧那一下 119 °/s）；关节加速度两者同级（p95 4）。原因：① smooth 项只覆盖关节 sin/cos 和 root 位置，没有 root 旋转；② 逐帧灌位置的模型原始输出本身更抖（无 guidance 骨盆 302–318 °/s、root 平均漂 0.39 m/s，稀疏版 160 / 0.10）。用户确认稀疏版没有任何骨盆/腰约束，腰是模型自己出的。逐帧版两份到此为止。
- `run_pos_inloop.sh` 支持 `CFGS="name guide dx dy dz|..."`，诊断加骨盆角速度；新 `run_pos_teleop.sh <ckpt> <pack> <tag> <gpu>`（`TAKE=`、`OBJZ=`）：真机 clip 自己的物体路径每 30 帧取点 + 自己的起手（头置零），另渲染真机原动作作参照。
- 稀疏 cube `waypoint_pos_cube40k` 四条新轨迹（in-loop）：抬 10 右 25 → 离面 max 0.8 cm、盒子离水平 p50 19°、root 漂 5.9；抬 25 前 30 → 2.1 cm、47°、9.4；抬 25 左 30 → 0.9 cm、46°、3.0；抬 40 前 20 → 0.7 cm、37°、5.4。四条速度 1.1–1.3 / 0.3–0.4、加速度 12–14 / 5–6、腰 |pitch| 3–6°、盒子掌心系 rot ≤1.3°。抬得低倾斜小、位移大倾斜到 46–47°。视频 `assets/pos_cube_more_tasks.mp4`（2×2）。
- 真机 teleop `pink_cube-2026_03_04_session_105359_005`（cube pack test；起手盒子 z 0.86，`OBJZ` 放宽到 0.6–1.3 才选得到）：in-loop → 离面 max 0.9 cm、盒子掌心系 1.4 cm / 0.9°、盒子离水平 p50 16 / max 20°（真机 10 / 16）、腰 |yaw roll pitch| 15/6/19°（真机 11/4/17）、root 漂 4.3 cm（真机 3.9）、速度 0.7 / 0.2（真机 0.7 / 0.2）、加速度 11 / 4（真机 9 / 3）、骨盆角速度 p50 3（真机 2，max 114 在第 0 帧）。无 guidance：离面 max 12.4、掌心系漂 15.5 cm、速度峰值 11.7。视频 `assets/pos_cube_teleop_ref_vs_model.mp4`（真机 | 无 guidance | in-loop），资产 `assets/pos_cube_teleop/`。

## 2026-09-04 04:40 — in-loop 加腰 roll/pitch 项（用户要求"少一点摇摆"）（worker）
- 复用 `guidance_loss` 的 posture 项（所选关节角 |q| 的 L1 拉向 0），`TASK_POSTURE_JOINTS=waist_roll,waist_pitch`（yaw 不管）；`run_pos_inloop.sh` 加 `W_POSTURE` / `POSTURE_JOINTS` 环境。稀疏 cube 模型 6 条轨迹，权重 1 与 3。
- w=1：腰 roll/pitch 均值 0.0–0.2°（之前 1–6°，等于冻住），yaw 5–11° 不变；手锁（掌心系 rot ≤1.2°）、离面 max 0.8–2.7 cm、速度 1.2–1.3 / 0.3–0.5、加速度 13–17 / 5、root 漂 4–11 cm 与不加时同级；盒子倾斜不变（19–48°）。w=3：腰同样 0，但加速度峰值升到 24–29，无收益。取 w=1。视频 `assets/pos_cube_posture1_tasks.mp4`（2×3），资产 `assets/pos_cube_post1/`（w=3 只留服务器 `pos_cube_post3/`）。
- 用户问 waypoint 能否不限于每 30 帧、某段连续给：采样端 mask 任意（`build_cond_mask` 后可改任意帧），但稀疏模型训练只见过每 30 帧 + 起手 drop 的 pattern，逐帧模型只见过全给；混合 pattern 属分布外。`cond.waypoint_random`（40% 随机 3–12 帧、30% 步长 5/10/30、30% 逐帧）09-02 在 `waypoint_inpaint_rk` 上试过，当时结论是 inpainting 家族手不跟物体——但那是 in-loop lock 之前、合并数据之前。要支持"某段连续、其余稀疏"，建议训 `waypoint_pos` + `waypoint_random=True`（位置 only），待用户点头。

## 2026-09-04 05:30 — 后置滤波去残余抖动（用户："filter 一下把抖动去掉"）（worker）
- 残余抖动定位：骨盆旋转第 0→1 帧 150–187 °/s（给定起手 vs 模型第 1 帧的台阶），第 16–22 帧 50–55 °/s；关节加速度峰值 13–17（腰 pitch / 左臂，第 1–2、22–28 帧）。
- `draft_scripts/filter_traj.py <in.npz> <out.npz> --hz 4`：零相位 Butterworth（2 阶、filtfilt）作用在关节角、root 位置、root 旋转（相对第 0 帧的 rotvec）；第 0 帧严格保留（修正量 8 帧内淡出）；物体按第 0 帧"物体在掌心系的位姿"刚性重焊到滤波后的手上（锁定精确）。npz 保留 `q_unfiltered`。
- 6 条轨迹扫 3 / 4 / 6 Hz：加速度峰值 13–17 → 6–7 / 8–9 / 10–11，均值 5 → 1–2；骨盆角速度峰值 145–187 → 70–86 / 85–106 / 109–136；脚漂 3.6–5.1 → 1.1–1.5 / 1.6–2.2 / 2.3–3.2 cm；掌心离面 max −0.1（精确贴面）。代价：物体不再严格过 waypoint，miss max 2–6 cm（三个截止差不多，主要来自重焊：原输出掌心离面本就 0.8–2.7 cm）。取 4 Hz。
- 视频 `assets/pos_cube_posture1_filt4_tasks.mp4`（2×3）、`assets/pos_cube_f20r25_filter_before_after.mp4`，资产 `assets/pos_cube_post1_filt4/`。

## 2026-09-04 07:30 — 存档 + 代码收敛到稀疏方案（worker）
- 用户拍板稀疏位置-waypoint 方案，要求存档并清掉支线代码。先按原样提交 `4be2611`，打 tag `sparse_pos_v1`（清理前的完整状态，所有支线在这里可找回）。
- 核心只留一条路径：`HOI/configs.py` 只有 `waypoint_pos`；`cond.py` 只有 waypoint_every / start_pose(+drop) / waypoint_rot（去掉 static / end_pose / root_waypoint / waypoint_random / waypoint_drop）；`coarsenet.py` 去掉 mask_ind；`losses.py` 只留 L_fk / L_obj_pts / L_in_hand（去掉 L_anchor(win/tri) / L_bound / L_fk_vel / L_hand 注释块）；`process.py` 去掉 eps-correction guidance、text/waypoint CFG（`_CFGModel`）、`way/hand/hold/root` 项、`TASK_GUIDE_CHANNELS`、normalize_terms，`sample(x_known, cond_mask, replace_mask, guide={...}, guide_steps/iters/lr)` 一律逐步灌入 + warm start，`guidance_loss` = floor + lock + feet + posture(waist_roll/pitch) + smooth；`evaluate(cond=recipe cond)`；`train.py` 随之简化。545/234/111/142 行 → 317/98/52/25。
- 采样脚本：`task_pass.py` 重写为只走稀疏位置路径（去 GRIP_IK、blend 后处理、dense/IMPOSE=2、WP_ROT、slide profile、双面板渲染），默认值 = 定型配方（ddim20、20 步 × 100 次、lr 0.05、lock 5 / feet 1 / smooth 20 / posture 1 on waist_roll,waist_pitch），379 → 245 行；新 `hoid_common.py`（XML_DIR / build / stamp / render_pair）替代 `sample_fixab.py`；新 `traj_metrics.py` 统一指标（run_pos_inloop / run_pos_teleop 共用）；`anchor_response.py` / `sample_merged.py` / `eval_anchor_ckpt.sh` 改到新 API（无 blend、ddim20、位置 only）；`grip_ik_render.py` 只留 IK 函数（level_start_pose 用）。删除 19 个死脚本（08-27 A/B diag_*、guide_sweep、smoke_guidance_terms、queue_dense_pos、head_consistency、task_long、eval_by_corpus、task_vis_error、sample_blend、sample_fixab 等）。
- 回归验证（py_limx）：清理后 `task_pass` 默认参数跑 f20r25，`q_raw` 与清理前 `pos_cube_post1/f20r25` 最大差 3.7e-9（同一结果）；teleop GT 路径无 guidance 与之前数字一致（离面 p50 1.0 / max 12.4，掌心系漂 15.5 cm / 16.4°）；`HOI.train` 260 步冒烟（含 held-out）通过；ckpt 加载 + `evaluate` 通过；anchor_response / sample_merged / task_vis_waypoints / filter_traj / traj_metrics 全部跑通。

## 2026-09-04 08:40 — 随机密度 waypoint + 末帧姿态（用户要求，worker）
- 用户："waypoint 位置随机、密度随机，一段连着给、一段不给；末帧物体要能同时给 pos 和 rot。"
- `cond.py`：`waypoint_random=True` 每条样本随机取关键帧（`_random_keyframes`：30% 散点 2–12 帧、25% 1–3 段连续 3–30 帧、20% 步长 5/10/15/30、15% 逐帧、10% 不给），第 0 帧恒给；末帧位置以 `end_obj_p` 给、在此基础上末帧旋转以 `end_rot_p` 给。固定 regime 逐位不变（与清理后版本 `torch.equal`）。新 `anchor_cond_mask(x, anchors, end_rot)` 供采样端任意帧集合。recipe `waypoint_rand`（end_obj_p 0.7 / end_rot_p 0.5，其余同 `waypoint_pos`）。
- `task_pass.py`：`TASK_ANCHORS="1,15,19,32,60-80"`（帧/区间任意）、`TASK_END_ROT=1`（末帧旋转灌入）、`TASK_END_RPY="r,p,y"`（末帧姿态相对水平的世界系偏转，度）；npz 存 `task_rot_world` / `end_rot`，`traj_metrics.py` 报末帧姿态误差。默认 anchor 不变，f20r25 回归仍逐位一致（3.7e-9）。用现有固定模型跑乱给 + 末帧 yaw 30°：位置全到位（硬灌），但手离盒 max 25 cm——分布外，符合预期。
- 训练 `HOI/ckpts/waypoint_rand_cube40k`（GPU0，cube pack，40k，同超参）；5.5k held-out 0.318。队列 `draft_scripts/queue_rand_eval.sh` 训完自动跑：标准评测（`rand_std`，固定 anchor 六轨迹 + 响应 + held-out）、乱给组（`rand_irr`：scatter 1/15/19/32/119、scatter 无末帧、dense_gap 40–70+119、dense_early 1–20、end_only 119、末帧 yaw 45° / pitch −30° / 水平）、teleop（`rand_teleop`）。

## 2026-09-04 10:10 — bug：第 0 帧物体旋转没被灌入（worker）
- 用户问 process.py 有没有问题，顺着查到采样端：`task_pass` 的 impose mask 只灌起手 pose 和 anchor 位置，第 0 帧旋转只 condition 不 impose（09-03 位置-only 版起就这样）。inpainting 训练下模型对给定通道的预测没训过：第 0 帧 rot6d 输出 `[1.19, −0.13, −0.21, 0.08, 1.14, 0.30]`（应为单位阵），起手盒子离水平 17–19°（起手 pose 本身 0°），lock 再把全程锁在这个错握姿上。修：impose mask = cond mask（含第 0 帧旋转、末帧旋转）。
- 修后重跑（稀疏 cube 模型，默认配方含腰项 w1）：六轨迹盒子离水平 p50 f20r25 46→29、r40 35→52、抬 10 19→22、抬 25 前 30 47→19、抬 25 左 30 44→18、抬 40 37→30（max 仍 50 上下，中段还是翻）；手锁、丝滑、脚站定同级。teleop：离水平 p50 13 / max 22（真机 10 / 16；修前 16 / 20），离面 max 1.5，掌心系 3.8 cm / 1.1°。视频 `assets/pos_cube_rot0fix_tasks.mp4`、`assets/pos_cube_rot0fix_teleop.mp4`。之前所有位置-only 结果的"盒子倾斜"都含这 ~18° 的起手误差。
- `waypoint_rand_cube40k` 训完（40k held-out 0.210），评测队列已用修后的采样器启动。

## 2026-09-04 11:30 — waypoint_rand 结果：稀疏 anchor 处"闪跳"→ 加物体平滑项；末帧姿态到位（worker）
- `waypoint_rand_cube40k`（40k held-out 0.210）用默认配方（lock 5 / feet 1 / smooth 20 / posture 1）跑固定六轨迹 + 乱给组：位置全过 waypoint（硬灌），但 anchor 帧上物体"闪"一下——手离盒 max 14–41 cm 只出现在被灌的帧，前后帧正常。原因：smooth 项只压身体（关节 sin/cos + root 位置），物体通道在被灌帧与相邻模型帧之间没有连续性约束，lock 在那一帧被硬灌的位置顶掉。
- `process.guidance_loss` 加 `w_smooth_obj`（物体位置 + rot6d 的速度/加速度平方 ×50，同 smooth 的形式）；`task_pass` 环境 `TASK_W_SMOOTH_OBJ`（默认 0，本轮 20）。先只做位置通道：闪跳消失，但末帧给旋转的任务末帧姿态差 24°（旋转通道同样在灌入帧跳）；扩到 rot6d 后末帧姿态误差 0°。
- 加 smooth_obj=20 后（`rand_sobj_*`）：固定六轨迹 + scatter 1/15/19/32/119、dense_gap 40–70+119、dense_early 1–20、end_only 119 全部手锁（掌心离面 max ≤0.7 cm、盒子掌心系 rot ≤1.1°）；末帧 yaw +45° → 姿态误差 0.0°、离面 max 0.3 cm、掌心系 1.0 cm / 1.1°、root 漂 19.7 cm；pitch −30° → 0.0°、0.4 cm、1.0 cm / 0.7°、20.5；水平 → 0.0°、1.9 cm、4.7 cm / 0.9°、20.2。代价：root 漂 10–21 cm、腰 yaw 14–34°（稀疏固定模型 4–11 cm、5–11°）；盒子离水平 p50 20–43°（没给旋转时仍是模型自己的选择）。
- 视频 `assets/rand_std_tasks.mp4`（固定六轨迹）、`assets/rand_irregular_waypoints.mp4`（乱给组）、`assets/rand_teleop_ref_vs_model.mp4`、`assets/rand_end_attitude.mp4`（末帧 yaw45 | pitch30 | 水平），资产 `assets/rand_sobj_endrot/`。
- 待拍板：smooth_obj=20 是否设为默认（固定稀疏模型同样受影响，未重跑）。

## 2026-09-04 12:10 — 末帧"手掌朝下"（用户要求，worker）
- 起手左掌法向为世界 −y（盒子在左手内侧），掌朝下 = 末帧物体绕世界 x 转 +90°（`TASK_END_RPY=90,0,0`，smooth_obj 20）。`rand_sobj_palmdown/`：前 20 右 25 抬 25 → 末帧掌法向 (−0.02, 0.01, −1)、姿态误差 0°、离面 max 0.4 cm、掌心系 1.6 cm / 0.9°、腰 yaw 36°、root 漂 28.9 cm；右 40 抬 25 → (−0.01, 0.02, −1)、0°、2.1 cm、5.2 cm / 1.1°、腰 yaw 21°、root 漂 44 cm。翻掌 90° 的代价是 root 漂和腰 yaw 比 yaw45/pitch30 任务再大一截（20 → 29–44 cm）。视频 `assets/rand_end_palmdown.mp4`。

## 2026-09-04 12:50 — 固定间隔模型 + 末段 IK 翻掌（用户："随机版有点呆，试试固定间隔版 + IK 微调让手掌朝下"）（worker）
- 新 `draft_scripts/palm_ik_finish.py <in> <out> --normal 0,0,-1 --frames 40`：最后 40 帧 smoothstep 把腕旋转从模型自己的姿态插到"掌法向 = 目标"（最小旋转），掌心位置按"盒子中心留在模型物体路径上"反推；Adam 重解持物侧 7 个臂关节（位置 + 旋转 + MuJoCo 关节限位 + 平滑 + 对模型的小偏离），其余关节/root 不动；盒子按第 0 帧掌心系位姿刚性重焊。
- 稀疏 cube 模型（默认配方）两条轨迹（抬 25）：前 20 右 25 → IK 前末帧掌法向离 −z 24°，IK 后 0.2°；右 40 → 52° → 0.1°。两条 IK 后离面 max −0.1（精确贴面）、掌心系漂 0、无关节触限、速度峰值不变（1.2–1.3），加速度峰值 17/18 → 23/31。代价：重焊后 waypoint miss max 3.9 / 3.8 cm（来自模型原输出掌心系漂移 3.9 / 3.8 cm，与 filter 同源）。root 漂 8.0 / 9.2 cm、腰 yaw 10 / 12°，远小于随机模型硬灌末帧姿态的 29–44 cm / 21–36°。视频 `assets/sparse_end_palmdown_ik.mp4`，资产 `assets/sparse_palmdown/`（`*_ik/` 为 IK 后）。
