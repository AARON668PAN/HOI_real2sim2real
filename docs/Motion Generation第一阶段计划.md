# Motion Generation 第一阶段计划

> 来源：Feishu Docs — `https://cwjgfm21di.feishu.cn/docx/UOf2dd3HRop376xBTb...`
> 作者：Bob

## 1. 项目目标

本项目通过 motion generation，为 RL teacher policy 训练提供 reward 和网络输入，降低训练难度。第一阶段要求实现以下动作的生成：

| 任务 | 运动边界 | 关键条件 | 备注 |
| --- | --- | --- | --- |
| **单手原地 pick and place**（以下称 p&p）<br>小物体从起始 SE(3) pose 抓起，放到指定 final SE(3) pose | 双脚保持，root 只允许自然平衡摆动；左右手均应覆盖 | 单手可抓；物体不小于手掌尺度；若数据中不存在物体 pose 数据，仅存在机器人运动数据，可以默认物体相对手掌在抓起后保持固定 pose | |
| **双手原地抱起**<br>体积大小不允许单手抓起的物体，双手建立接触后抬升并稳定保持。 | 原地搬起；不要求移动或再放置 | | |
| **走到可见小物体前，站稳后执行单手 p&p** | 物体初始状态下在机器人头部 FoV 内，距离 ≤ 2 m；移动路线中无障碍物。当前机器人使用 d435 相机，在 640 × 480 分辨率下，水平 FoV 约 54.7°，竖直 FoV 约 42.4° | | |
| **走到可见大物体前，站稳后执行双手抱起** | 物体初始状态下在机器人头部 FoV 内，距离 ≤ 2 m；移动路线中无障碍物 | | |
| 单手持物移动并放置，抓取后移动到视野内位置，再放到指定 pose。 | | | 是否作为本阶段目标待讨论 |
| 双手持物移动并放置，抱起后移动，将大物体放到指定 pose。 | | | 是否作为本阶段目标待讨论 |

### 本阶段任务还默认

- 目标物体从任务开始即在相机 FoV 内；无需主动搜索。
- 交互时 torso/head 基本朝向物体，环境无必须绕开的障碍。
- 物体可被预先分类为 single-hand 或 bimanual graspable。
- 抓取后物体相对手的姿态固定；双手任务固定两个相对变换。
- 运动生成只是 reference，物理精确性由后续 RL reward 调整。
- **当前 Oli 可达性边界**：WBT 尚不能稳定摸到地面，现阶段将可操作物体最低高度暂定为离地约 30 cm。机器人目前最高可操作高度为 1.5 m。

### 本阶段明确排除

- 不考虑导航及避障、长距离移动或目标移出视野后的搜索。
- 不考虑灵巧手指、重抓、手内旋转、工具使用或精细装配。
- 不考虑 articulated object、动态目标和多人协作。

## 2. 开发流程

### 2.1 数据准备

基于之前提到的项目目标，对训练数据有以下要求：

- 数据包含人体全身运动及物体轨迹。若数据中无物体轨迹，可以默认物体在抓起后相对手腕保持固定。通过该方法从人体数据中生成物体轨迹。
- 数据要求包含双手及单手 pick and place 操作，且要求物体的起始与结束 pose 有一定随机分布。位置按机器人可达域分箱，不只随机平移。

目前可能可以考虑的数据源包括：

| 数据源 | 规模与字段 | 主要贡献 |
| --- | --- | --- |
| **OMOMO / FullBodyManipulation** | 约 10 h、15 个物体；高质量全身与物体运动。 | 双手抱起、搬运、放置；CHOIS 原训练分布。 |
| **HIMO** | 3.3K 4D HOI 序列；4.08M 3D HOI frames | 单手物体操作数据 |
| **GRAB** | 10 名受试者、51 个日常物体；SMPL-X、手、物体 3D pose 与 contact。 | 小物体单手抓取和全身姿态。 |
| **HUMOTO** | 735 sequences、7,875 s@30 fps、63 个物体；艺术家清理的身体/物体动画。 | 单手日常物体、完整任务流和文本。 |
| **ParaHome** | 486 min、207 sequences、38 名受试者、22 个物体；6D pose、SMPL-X、contact、text。 | 桌面、小物体、连续家居操作与高度变化。 |
| 本地真机采集数据（NAS） | 11.5 小时真机采集数据，包含 WBT 直接输入 | 最符合真机运动情况，但数据重复度高，仅为 7 个不同任务，任务内物体小范围随机，需要讨论后确定是否使用 |

原始数据不直接进入训练。所有来源必须先生成同一个版本化 record，并保存原始来源、转换链、mask 和质量指标，使每条训练样本可追溯、可排除、可重建。数据保存在公司本地 NAS 上。

```
MotionRecordV1
├─ meta: sequence_id, source, subject, object_id, task_id
├─ time: fps=50 Hz, timestamps, valid_mask
├─ human: body_model, root, joints, rotations
├─ robot: base, q[31], dq[31], key_bodies
├─ object: position, rot6d, velocity, geometry_id
├─ contact: wrist_L/R, foot_L/R, confidence
├─ phase: approach ... release ... recover
├─ condition: text, XYZ waypoint, final SE(3), wrist pose
└─ provenance: transforms, retarget_config, quality_scores
```

**统一约定**

- 长度单位为米，角度为弧度；世界坐标采用 Z-up。
- 学习旋转使用 rot6d；任何 quaternion 边界显式写明 `wxyz` 或 `xyzw`。
- 统一下采样到 50 Hz，保留抗混叠和原始时间戳信息。
- Oli 身体为 31 DoF，另有 2 个 binary hand states；手状态不混入 body joint order。
- 所有"缺失"由 mask 表示，禁止用零值暗示 unknown。
- 物体几何、pose 与手腕相对 pose 必须处在明确坐标系中。

### 2.2 数据处理

Retarget 不是视觉复刻人体动作，而是在保留任务相关交互关系的前提下，求一个 Oli 可实现的运动学解。手腕—物体、足端—地面和支撑面关系的优先级高于无关肢体的逐点贴合。

**硬约束 / 拒绝条件**

- 超出 Oli joint hard limit。
- 严重自碰撞、脚/身体穿地或物体穿透、脚滑。
- 交互阶段腕部不可达或 contact 次序反转。
- 最低高度、FoV 或正面站位不满足当前 WBT 能力。

**软约束**

- 关节安全 margin、速度与加速度、动作平滑。
- 双脚 stance 间距、两脚间 yaw 角度与 torso pitch。（运动风格美化）

### 2.3 模型训练

使用 CHOIS 的网络架构，不从零设计另一套生成网络。需要的修改如下：

- 物体 way point 由 `[x, y]` 改为 `[x, y, z]`
- 物体最终目标位置改为目标位置 + rot6d
- CLIP 根据新的任务添加新的 text

### 2.4 数据生成

最终需要得到数据生成 SOP，给定一任务，在仿真中添加一定 randomization，模型推理生成数据，并通过审查代码，输出到数据库中。有以下要求：

- 物体及机器人初始位置有一定范围随机，随机范围在数据生成前，根据任务特定情况，人为定义。
- 数据生成需要满足在一定随机范围内均匀分布。当某个随机位置下，数据生成成功率已经到达指定数量，则不再生成该随机位置的数据，直到均匀分布内数据均满足数据数量后，程序停止。
- 生成过程中或结束后，使用代码或 AI 审核数据，不满足数据要求则丢弃，数据要求包括：

| 质量项 | 定义 |
| --- | --- |
| Joint Limit | Oli 机器人关节限位，具体数据可以参考其 urdf |
| Feet angle / stance | 脚间距、左右脚 yaw 差、stance 时足端速度 |
| 驼背 / torso | torso pitch/roll 相对任务阶段的可接受区间 |
| FoV | 物体包围盒中心/关键点在 FoV 范围内 |
| Hand-object | contact 时 wrist-object relative pose residual |
| Object support | 物体与桌面/低台/地面的非穿透和放置稳定 |
| Smoothness | q velocity、acceleration、jerk 与 phase 边界连续性 |
