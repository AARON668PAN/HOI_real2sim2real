# 训练入口：两个模型，一份代码

两个任务共用 `coarsenet/train_coarsenet.py`（同一表征、同一网络、同一数据管线），
**区别只在 conditioning mask 给了哪些通道** —— 这是刻意的：导航的末帧和抓取的起手帧
因此天然是同一格式，接缝不需要任何转换（见 `../pipeline/README.md`）。

| | manipulation.sh | navigation.sh |
| --- | --- | --- |
| 给定 | 物体整条轨迹、帧 0 整身姿势 | 帧 0 + 末帧整身姿势、每 30 帧 root 位置+朝向、物体位姿 |
| 生成 | 机器人全身 + 接触标签 | 中间帧的全身行走 + 接触标签 |
| 开关 | `--conditional --full-object --start-pose` | `--nav`（一个预设，展开成左边那套 + end-pose + root 路点） |
| 最优 | `hu_d04_v14b_fast`, held-out 0.125 | `nav_v1` 0.078；滑行比 0.304 是当前瓶颈 |

两份脚本都是薄封装：环境变量覆盖超参（`EXP= DATA= STEPS= BATCH= LR=`），
多余参数原样透传给 `train_coarsenet.py`。

## 在哪跑

训练在 gpu5090（本机没有 torch 环境）。流程：

```bash
bash scripts/remote.sh sync                                # 推代码
bash scripts/remote.sh run nav1 'bash train/navigation.sh' # 起任务，活过 ssh 断开
bash scripts/remote.sh logs nav1                           # 跟日志
```

checkpoint 落在服务器 `hoifhli_release/experiments/<EXP>/weights/model-*.pt`，
不回传（rsync 排除了 experiments/）；要本地用就 `remote.sh pull`。

## 数据从哪来

两个模型当前吃同一份 `hoifhli_release/data/hu_d04_v7/`（train/test pickle +
归一化统计量 + object_geo.p，服务器为准）。它由 `coarsenet/preprocess_omomo.py` 从
`data/hu_d04_tasks/`（重定向后的 t1–t4）生成。

导航的已知数据缺口：这份语料里空手行走窗口只占 0.9%（2026-08-12 测），所以
nav 系列滑行比停在 0.3 附近。补给线是 `data/raw/humanml3d/`（AMASS 下载中）→
重定向到 HU_D04 → 并入训练集；见那边的 SOURCE.json。

## 配方为什么长这样

- `batch 128 + lr 4e-4 + 20k 步`：与 `batch 32 + 2e-4 + 80k` 对照，held-out
  0.125 vs 0.182，耗时 32 vs 72 分钟（2026-08-11）。
- `--loss-w-feet 3.0 --feet-gt-gate`：feet 项曾因单位意外只占目标 3.3%；gt-gate
  是因为自门控在权重 10 时把预测的支撑相压塌到 0（v9b 事故）。
- `--loss-w-obj-pts-in-hand 0.5`（仅 manipulation）：抓稳后物体在腕系里不许滑。
- 导航不加任何手/物体几何项：导航阶段手里没有东西。
