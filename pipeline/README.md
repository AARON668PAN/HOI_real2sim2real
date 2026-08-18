# pipeline/ —— 两个模型之间的接口

导航和抓取是两个模型、一次交接。这个目录放的是交接本身：采样入口、格式转换、
拼接、验收。**接口的核心约定只有一条：**

> **导航的末帧 keyframe = 抓取的起手帧，同一个 qpos，逐位相同。**
> 两个模型都在训练时把这一帧作为 given 通道（`--end-pose` / `--start-pose`），
> 采样时逐去噪步硬替换，所以交接处没有"平滑"，没有误差，没有接缝要抹。
> （靠后处理弯行走尾巴去凑姿势的旧路线已废弃：弯 30 帧的代价是那一秒滑行比
> 0.09 → 0.54。两端都能钉住之后不再需要。）

## 轨迹交换格式（.npz）

所有阶段间传递的轨迹都是这一种文件，`render_traj.py`、`traj_metrics.py`、
本目录所有脚本通吃：

```
qpos          [T, 7+31+7]  float32   root(3+4 wxyz) + 31 关节 + 物体(3+4 wxyz)
fps           标量                    30
object        str                     物体名，决定加载哪个 MJCF
seq_len       int32                   真实帧数；之后是 padding
contact       [T, 2]       float32   左/右腕接触标签
feet_contact  [T, 4]       float32   L跟 L尖 R跟 R尖
text / seq_name                       溯源用
```

坐标一律世界系、z-up、米。模型内部的 yaw 对齐/归一化（`dataset.canonicalize_qpos`）
不外露 —— 出了采样脚本就是世界系。

## 各脚本管什么

```
nav_walk.py          导航采样入口：路线(世界系折线) + 起手npz + 末端keyframe npz
                     → 行走轨迹。窗口 120 帧，长路线自动链式拼接（窗口 N 的末帧
                     原样成为 N+1 的起手帧）。--end-npz 给抓取样本，就完成了交接
                     的前半。
                     --dense-route（带路点的 checkpoint 建议常开）：把"条件"和
                     "强加"解耦——条件输入保持训练时的稀疏路点，去噪强加则按
                     "知不知道真值"分配：root xy 每帧沿路线钉（杀掉 7.8 cm 的
                     路点矫正 snap），z/朝向中间一帧不钉（杀掉 19 mm 的骨盆
                     弹跳——路线给不出真实步态的起伏，摁错误值上去就是抖），
                     端点整身姿势照旧钉死。实测三项尖峰全部回到自由帧水平。
coarsenet/sample_coarsenet.py   （在包里，不在这个目录）抓取采样入口。
                     nav 训出的 checkpoint 也用它评测（--cond-from test 回放）。
nav_eval.py          导航验收：条件命中(应为 0)、滑行比(traj_metrics 的唯一实现)、
                     钉住帧的接缝比(v9d 教训：不训进去就是 46-61°)。
stitch_nav_grasp.py  拼接工具箱：align_end_to（刚性变换钉终点）、inertialize
                     （临界阻尼弹簧混速度）、land_on_pose（弯尾——已被 end-pose
                     取代，留作对照）。
nav_walk_to_pt.py    我们的 npz → 上游 omomo_source .pt 格式（joints 162:318、
                     物体 318:325），只在需要喂回上游工具链时用。
ik_pnp.py            不走扩散模型的旁路：原地单手 A→B 纯 IK，只有 7 个手臂关节
                     是变量（root/腿/腰全冻结——下半身指标是构造保证，不是优化
                     结果）。侧握竖直握把（新资产 handlebar，4x4x16 cm），物体
                     轨迹脚本给、支持空中旋转（--yaw-deg/--tilt-deg 鼓包），手
                     位姿刚附着 T_hand = T_obj ∘ T_off。已知硬件边界写在文件头：
                     右肩 roll 内收限位 +5° ⇒ 接近方向固定正前方、A/B 必须在
                     同侧手臂前方走廊（y ≤ -0.14）。输出同一种 npz。
```

## 端到端一遍

```bash
# 1. 抓取段（它的第 0 帧就是要交接的 keyframe）
python -m manip.coarsenet.sample_coarsenet --ckpt <manip.pt> \
    --data-folder ./data/hu_d04_v7 --cond-from test --num 1 --out-dir /tmp/grasp

# 2. 导航段：走到 keyframe 上（--end-npz 取 grasp 的第 0 帧为末帧条件）
python pipeline/nav_walk.py --ckpt <nav.pt> --data-folder ./data/hu_d04_v7 \
    --route 0,0 1.5,0 2.5,1.0 --object largebox --object-xy 3.0,1.5 \
    --end-npz /tmp/grasp/sample_0.npz --out /tmp/walk.npz

# 3. 验收 + 渲染
python pipeline/nav_eval.py --dir /tmp --glob walk.npz
python scripts/render_traj.py --npz /tmp/walk.npz --npz /tmp/grasp/sample_0.npz \
    --object largebox --view body --foot-markers --out chain.mp4
```

拼接处不需要 inertialize：末帧=起手帧含速度上下文各自成立，实测接缝比 1.3–1.5
（自由帧的 1 倍多一点），肉眼不可见。真值对照与全部数字见 nav_eval.py 的文档串。
