# HLI (hoifhli_release) on RTX 5090 — setup notes

原 repo 的 `README.md` 环境是 **Ubuntu 20.04 / Python 3.8 / CUDA 12.4 / PyTorch 1.11.0**,
跟 RTX 5090 完全不兼容。这份文档记录为了在 5090 上跑起来做的每一处改动。

**状态:已跑通。** `scripts/sample.sh` 实跑生成了 152 条完整长序列
(CoarseNet → GraspNet → RefineNet → FingerNet → 导航拼接 全流程)。

```bash
conda activate hoifhli
cd /home/yan/real2sim2real/hoifhli_release
bash scripts/sample.sh        # 注意:这是跑整个测试集,不是单条 demo
./make_videos.sh 8            # 把渲染好的帧拼成 mp4
```

---

## 为什么原环境跑不了

RTX 5090 是 Blackwell 架构,compute capability **sm_120**。

| 原 pin | 问题 |
|---|---|
| `python=3.8.18` | PyTorch ≥2.7 最低要 3.9 |
| `torch==1.11.0` + `cudatoolkit=11.3.1` | CUDA 11.3 完全不认 sm_120 |
| `pytorch3d=0.7.4=py38_cu113_pyt1110` | 死绑上面那套,必须重编 |

PyTorch **2.7.0** 是第一个官方支持 Blackwell 的版本(走 CUDA 12.8)。

## 目标环境

- conda env **`hoifhli`** / Python **3.10**
- PyTorch **2.7.1+cu128** / torchvision 0.22.1
- CUDA toolkit **12.8.93**(装在 env 内,提供 nvcc)
- pytorch3d **0.7.8**(源码编译)、TorchSDF 0.1.0(源码编译)
- 所有 CUDA 扩展用 `TORCH_CUDA_ARCH_LIST="12.0"` 编译
- `setuptools` 必须 **<81**(见下文)

---

## A. 环境隔离(这台机器特有,但不做一定踩坑)

`PYTHONPATH` 被 ROS Humble 污染,且 `~/.local/lib/python3.10/site-packages`
(232 个包)排在 conda env 的 site-packages **前面**,会静默遮蔽 env 里装的版本。

实际踩到的坑:`pip install torch` 时 pip 在 `~/.local` 里看到 `typing_extensions`
就判定"已满足"不装,等隔离生效后 `import torch` 直接 `ModuleNotFoundError`。

解法在 `$CONDA_PREFIX/etc/conda/activate.d/00_isolate.sh`:

```bash
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="12.0"   # sm_120
```

被 pip 跳过、需要 `--force-reinstall --no-deps` 补装的包:
`typing_extensions filelock fsspec jinja2 markupsafe networkx sympy mpmath`

## B. setuptools 必须 <81

setuptools 83 移除了 `pkg_resources`,而 TorchSDF 的 `setup.py` 还在 import 它。
降到 **80.10.2**。

## C. 依赖里的坑

- **pytorch3d 必须从源码编** —— 代码不只用纯 Python 的 `transforms`,还用了三个真
  CUDA kernel:`knn_points`、`sample_farthest_points`、`sample_points_from_meshes`。
- **`moviepy` 必须 <2** —— moviepy 2.x 删掉了 `moviepy.editor`,而 `sample.py` 正好 import 它。
- **`human_body_prior` / `body_visualizer`** 的 setup 声明要 Python ≥3.11,
  但代码在 3.10 上跑得好好的,用 `--ignore-requires-python` 装。
- **`psbody` 装不上没关系** —— `manip/ik/smplx_ik.py` 里在 try/except 中,
  缺了只是跳过一个可选可视化路径,会打印 "No module named 'psbody'",**那不是错误**。
- `tensorboard` 需要单独装(通过 `from torch.utils.tensorboard...` 引入,容易在依赖扫描里漏掉)。

## D. SMPL-X

**不需要重新申请** —— 机器上已有官方 2020 版,软链过来即可:

```
data/smpl_all_models/smplx/*.{npz,pkl}
  -> /home/yan/SMPL_Motion/Human3R/src/models/smplx/
```

(另一份完全相同的副本在 `/home/yan/PHC/data/smpl/`。)

---

## E. 源码补丁(共 3 处)

### 1. `third_party/TorchSDF/setup.py` — 上游 bug

`IGNORE_TORCH_VER` 在文件头注释里被文档化、在代码里被引用,但**从来没有从环境变量读进来**
(从 Kaolin 移植时漏了)。导致那个逃生舱完全不可用,而它硬卡 `torch <= 1.12.1`。

```python
IGNORE_TORCH_VER = os.getenv('IGNORE_TORCH_VER', '0') == '1'
```

编译时需 `export IGNORE_TORCH_VER=1`。

### 2. `third_party/TorchSDF/torchsdf/csrc/utils.h` — torch API 移除

`CHECK_EQ` 来自 glog,老版本 torch 的 `c10/util/Logging.h` 会重新导出,新版(~2.2 起)不再提供。
`CUDA_CHECK` 宏改用 `TORCH_CHECK`。

### 3. `grasp_generation/utils/energy.py` — **torch 语义变化(最隐蔽)**

```python
E_prior = torch.norm(...)
E_prior += (torch.norm(...) * 20)     # 原来:原地
E_prior = E_prior + (...)             # 改为:非原地
```

torch 1.11 上 `torch.norm` 的 backward 不保存自己的输出;新版路由到 `linalg_vector_norm`,
backward **要用自己的输出**。原地修改会撞版本计数器,报
`one of the variables needed for gradient computation has been modified by an inplace operation`。

这类问题不会报"缺什么",是同样的代码在新 torch 上语义变了 —— 改自己的代码时也要留意。

### 4. `sample.py` — repo 逻辑 bug(随机触发)

导航段的脚步裁剪循环从后往前找切点:

```python
flag = False
for cut_step in reversed(range(len(left_feet_contact))):
    if flag and (...): break
    if L[cut_step] != R[cut_step]: flag = True; continue
all_res_list = all_res_list[:, :cut_step]
```

如果整段里左右脚状态**始终一致**(导航距离很短、人基本没迈步),`flag` 永不翻转,
循环走到底 `cut_step == 0`,把整段裁成空张量,下游报
`cannot reshape tensor of 0 elements`。

作者机器上没撞到,是因为扩散采样随机 —— 换 torch 版本随机数流变了就抽到了这条。
兜底改成"找不到切点就不裁"(保留整段)并打印警告。

---

## F. 不做的部分:`physics_tracking/`

需要 **Isaac Gym**(已停止维护,官方转向 Isaac Lab),5090 上基本跑不起来。

这部分是论文里逐片段训练的 PPO tracker(4 秒运动训 2 小时),
**VLK(2026)自己也把它整个换成了 SceneBot**,所以对下游机器人工作价值有限。

## G. 其他没随 repo 发布的

**LLM planner 没有开源** —— README 里没有这部分。要用得按论文 supplementary 自己实现
(有完整 prompt 和 `ComputePositions` 伪代码)。

---

## H. 运行注意

- `scripts/sample.sh` 带 `--test_sample_res`,是**跑整个测试集**,不是单条 demo。
  每条序列约 200MB,152 条 = 39GB,约 15 小时。要快速迭代得自己改参数缩小范围。
- 渲染好的帧在 `results/<stage>/<wdir>/<seq>/vis/*.png`,但 mp4 只在完整跑完后才拼。
  中途停了就用 `./make_videos.sh` 自己拼。
