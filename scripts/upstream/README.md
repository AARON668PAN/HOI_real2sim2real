# 跑通上游 hoifhli_release 的采样流程

上游的 `scripts/sample.sh` **按 README 的步骤走是跑不起来的**。这里记录实际需要什么，
以及每一步是怎么确认的 —— 都是实跑出来的，不是读代码推断的。

## 1. 权重和小数据

```bash
cd hoifhli_release && bash scripts/download_data.sh     # 需要 gdown
```

拿到 379 MB 权重（`experiments/{cnet,rnet,fnet,navi}_release/weights/`）和 19 MB 数据
（物体网格、BPS、两个归一化统计量）。**不含 HumanML3D 或 AMASS 的动作数据，也不需要。**

## 2. SMPL-X

本仓库已有，在 `data/raw/smplx_models/smplx/`。上游期望的位置不同，软链过去：

```bash
mkdir -p hoifhli_release/data/smpl_all_models
ln -sfn "$PWD/data/raw/smplx_models/smplx" hoifhli_release/data/smpl_all_models/smplx
```

## 3. Python 依赖

装得上的：`moviepy==1.0.3`（2.x 移除了 `moviepy.editor`）、`wandb`、`ema_pytorch`、
`pysdf`、`scikit-learn`、`colour`、`plotly`。

装不上的三个，全部只服务于抓取生成和可视化，这条流程不碰：

| 包 | 为什么装不上 | 谁在用 |
|---|---|---|
| `torchsdf` | 不在 PyPI，要编译 CUDA 扩展 | `grasp_generation` |
| `psbody.mesh` | 要编译 boost | 渲染 SMPL |
| `body_visualizer` | 不在 PyPI | 渲染 SMPL |

`stubs/` 里是它们的占位实现。任何真调用都会抛异常，这是故意的 —— 静默返回错值比崩溃难查得多。

```bash
PYTHONPATH=scripts/upstream/stubs python sample.py ...
```

## 4. 还缺的：训练数据

排到最后卡在这里：

```
CanoObjectTrajDataset 找不到
  data/processed_data/cano_min_max_mean_std_data_window_120_joints24.p
→ 回落去从训练数据重算 → 数据不在 → ValueError: need at least one array to concatenate
```

`download_data.sh` 给的两个统计量都不是这一个（一个是 HumanML3D 的，一个在
`omomo_data/processed_omomo/` 下且文件名不同）。必须再跑
`scripts/download_training_data.sh` 的七个分卷。

**注意它开头是 `rm -rf ./processed_data`**，会删掉第 1 步下的物体网格。手动下载那七个
文件、跳过这一行。

## 单独调用导航模型

不要 `import sample`，它会把 moviepy → plotly → 抓取生成整条链拉进来。照抄
`sample.py:329` 的 `build_navi_trainer` 那二十行即可。踩过的坑：

* 起始姿势是 `24*3 + 22*6 = 204` 维，不是 24*6
* `overlap_frame_num=0` 会让滑窗采样输出零帧，而报错发生在下游的对齐处
  （`size of tensor b (0)`），完全看不出原因。官方默认是 90
* `rest_offsets` / `trans2joint` 在代码里**只读不算**，随训练数据发。用 SMPL-X 自己
  算会踩坐标系：SMPL-X 的 `Jtr` 是 y-up，模型表征是 z-up，喂进去骨盆高变成 -0.94 m，
  模型只走 6 cm。从它自己的参考动作反解也没成 —— 输出仍是退化的，而且没有参照物可以
  验证猜得对不对。这就是为什么第 4 步是必须的，不是可选的。
