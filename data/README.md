# Motion data layout

Everything here is gitignored (`/data/` in `.gitignore`). This file is the contract for
what goes where; `python scripts/datasets.py status` reports what is actually present.

```
data/
├── raw/                    what the publisher shipped. IMMUTABLE.
│   ├── omomo -> ../omomo_source
│   ├── parahome/
│   ├── grab/
│   ├── humoto/
│   ├── himo/               (empty until the access form is approved)
│   ├── humanml3d/          navigation's corpus: index/ = annotation repo (cloned),
│   │                       amass_smplx/ = AMASS SMPL-X drop point (DOWNLOADING --
│   │                       raw/amass_smplx still symlinks here, keep dropping there)
│   └── <ds>/SOURCE.json    provenance: home, licence, format, fetch date
├── records/v1/<ds>/        MotionRecordV1 -- the one schema all corpora convert into
├── subsets/<name>/
│   └── manifest.json       a SELECTION: sequence ids + why. No motion data.
│
├── omomo_source/           the real OMOMO location (raw/omomo links here)
├── OmniRetarget_Dataset/   upstream's retargeted G1 trajectories
├── omomo_objects/          object meshes
├── hu_d04_retargeted/      our retargeting output, per object
├── hu_d04_retargeted_WRONG_OBJECT_SCALE/   quarantined mistake, kept as the warning
│                           (report_hu_d04.py still reads it for before/after figures)
└── hu_d04_tasks/           t1-t4 task buckets, the input to preprocess_omomo.py
```

## 谁喂哪个模型

两个任务、五个语料，当前的对应关系（训练集本体在服务器
`hoifhli_release/data/hu_d04_v7/`，由 `coarsenet/preprocess_omomo.py` 从
`hu_d04_tasks/` 生成）：

| 任务 | 语料 | 状态 |
| --- | --- | --- |
| manipulation（抓取/搬运） | omomo + grab + parahome，重定向后 25485 窗 | 在训（v14 系列） |
| navigation（行走到 keyframe） | 同上凑合训（空手行走仅 0.9%，滑行比 0.30 卡在这） | nav 系列 |
| navigation 的正解 | **humanml3d**（AMASS 下载中）→ 重定向 → 并入 | 等数据 |

## The three rules

**1. `raw/` is never edited.** Not filtered, not renamed, not "cleaned up in place". Every
corpus arrives with its own conventions and they are preserved exactly, so the directory
stays byte-comparable with the publisher's release and re-downloadable from `SOURCE.json`.
Anything you want to change happens on the way into `records/`.

**2. Subsets are manifests, not copies.** A subset names sequence ids and records the
criteria that selected them. It does not duplicate motion data. Copying would cost N× disk
across overlapping selections, would silently go stale when a clip is re-fetched or fixed,
and would lose the one thing worth keeping six months later — *why* those clips. A manifest
is a few KB, diffs in review, and re-running its criteria against a grown corpus tells you
exactly what is new.

**3. Provenance travels with the data.** `SOURCE.json` sits beside every raw corpus. A
folder of `.zip` files with no record of which release it is, what licence covers it, or how
to get it again is not an asset.

This is the plan document's requirement (`docs/Motion Generation第一阶段计划.md` §2.1) —
"所有来源必须先生成同一个版本化 record … 使每条训练样本可追溯、可排除、可重建" — expressed
as a directory layout.

## Why OMOMO is a symlink

`coarsenet/paths.py`, `scripts/fetch_omomo.py` and `scripts/batch_retarget.py` all resolve
`data/omomo_source`. Moving it under `raw/` to satisfy the naming scheme would break the
retargeting pipeline and gain nothing, so `raw/omomo` links to it instead. New corpora go
directly under `raw/`.

## Access

Two of the five cannot be fetched by any script — not a network problem, a legal one:

| dataset | how |
| --- | --- |
| omomo | `python scripts/fetch_omomo.py` |
| parahome | `python scripts/datasets.py fetch --dataset parahome` (public Google Drive) |
| humoto | `python scripts/datasets.py fetch --dataset humoto` — **10% public subset only**; the full 735 sequences need an email request to Adobe Research |
| grab | register at grab.is.tue.mpg.de, accept the non-commercial licence **under your own name**, download SMPL-X models separately |
| himo | fill the Data Access form linked from the project page (needs name + affiliation) |

`python scripts/datasets.py status --why grab` prints the details for any of them.

## Subsets

```bash
python scripts/datasets.py subset --new pick_and_place_static
# edit data/subsets/pick_and_place_static/manifest.json -- fill in `sources`
python scripts/datasets.py subset --show pick_and_place_static
python scripts/datasets.py subset          # list them all
```

Manifests are small and meaningful. Consider committing them somewhere tracked even though
`data/` is not — they are the record of what any given training run was actually built from.

## 四个 task 子集：筛选规则

`python scripts/build_task_subsets.py` → `subsets/t1..t4/manifest.json`。每条 manifest 的
`filters` 字段带同一份机器可读副本，所以规则跟着数据走。

**1. 先切窗口,再量任何东西——除了 OMOMO。** 整条 GRAB 序列只有 12.4% 位移 < 30 cm（人先走到
桌前）；只取接触帧，95.8% 都在 30 cm 内。按整条序列分类会把整个语料放进错误的类。

OMOMO 相反：一条序列就是一个搬运动作，几乎没有"走过去"那一段——把窗口放宽到整条只让位移从
74.7 → 91.5 cm、原地占比 25% → 23%（161 条里 3 条换行）。而推断窗口反而制造碎片：最短 13 帧
（0.43 s），那条序列在磁盘上却有 152 帧，27 cm 位移在半秒里量出来被误判成"原地"。改成整条后
OMOMO 最短 72 帧（2.40 s）、中位 190 帧，够填满 120 帧训练窗口的从 33% 升到 90%，一条数据没丢。

| 语料 | 窗口 | 最短 |
| --- | --- | --- |
| GRAB | 接触标注非零的首尾帧 | 10 帧 = **0.083 s**（原生 120 fps） |
| ParaHome | 人写的 text segment，字幕含 put / take out / pick / place / move / bring / grab | 15 帧 = 0.5 s |
| OMOMO | **不切窗口**，整条序列就是一个搬运动作；物体须高于自身静止高度（5 分位）+ 5 cm 才算数 | — |

**2. 扔物体**，三条按顺序：

| 判据 | 阈值 | 实际扔掉的 |
| --- | --- | --- |
| 非搬运交互（按名字） | `doorknob` | 门把手是拧的，不是搬的 |
| 过大 | 最大尺寸 ≥ 80 cm | chair 88 / whitechair 92 / woodchair 88 / floorlamp 172 / clothesstand 150 / tripod 130 |
| 不可抱持（按名字） | `largetable` `smalltable` `monitor` `drawer` `microwave` | 桌面架在腿上；56 cm 平板只能捏边；抽屉微波炉是固定装置，"移动"其实是开合 |

**没有长宽比规则,是刻意的。** 细只在够长时才成问题，而 GRAB 最大的物体才 23.6 cm——长宽比
测试会误杀 banana 4.5:1、stapler 4.1、mouse 3.0、eyeglasses 3.1，全是要留的桌面物体。
`chair` 88.5 cm 但长宽比只有 1.3，正是它从旧的"≥80 cm **且** ≥2.5:1"双条件里漏掉的原因。

**3. 扔段落**（ParaHome 特有）

- 被操作物体 = 该段自身位移最大的那个。不解析字幕：字幕会写 "STH"、"ingredients"，有时一次点两个。
- 位移 < 3 cm 整段扔——说明字幕讲的是别的事（开门、搅拌）。
- **一段只允许一个物体移动 ≥ 3 cm。** 40%（542/1363）是多物体段；挑位移最大的会把它们静默
  标成单物体 p&p，而第二个物体的轨迹下游完全不知道，等于一只手伸向一个不存在的东西。

**4. 两条轴分类**

| 轴 | 量什么 | 阈值 |
| --- | --- | --- |
| 原地 vs 走过去 | 骨盆水平位移，相对窗口自己的第一帧 | 30 cm |
| 单手 vs 双手 | ParaHome：两只手腕同时在物体上的帧占比。GRAB / OMOMO：物体最大尺寸 | 50% / 30 cm |

手数分两套，因为尺寸这个代理在 ParaHome 上**两个方向都错**：41 cm 的 pan 用手柄单手拿
（双手接触 0–4%），24 cm 的 pot 两只手抓两个耳（79%）。实测各物体中位数排开是
`0,0,0,4,6,19,21,23,28,30,40 | 79,80,89,89`，50% 落在那个空档里而不是切穿分布。
GRAB（≤ 24 cm）和 OMOMO（≥ 36 cm）从不被问到临界情况，尺寸够用。

**结果**

| | grab | omomo | parahome | 合计 |
| --- | --- | --- | --- | --- |
| t1 单手原地 p&p | 1262 | — | 238 | 1500 |
| t2 双手原地抱起 | — | 198 | 26 | 224 |
| t3 走过去单手 p&p | 50 | — | 378 | 428 |
| t4 走过去双手抱起 | — | 614 | 106 | 720 |
| | | | | **2872** |

段长：中位 151 帧（5.0 s），最短 31 帧（1.03 s，全是 ParaHome），69% 够填满 CoarseNet 的
120 帧训练窗口。`min_frames` 那三个阈值（10 / 10 / 15）实际上从不咬到——注意 GRAB 是 120 fps，
所以 10 帧只有 0.083 s，同一个数字在三个语料里差 4 倍。要设下限请按秒设。

筛掉 638 段（3510 → 2872）：doorknob 23、chair 73、ParaHome 多物体 542。剩 63 种物体，
最大 55.5 cm（plasticbox）。

**还留着的一件事**：GRAB 保留了工具使用类的 intent（use / drink / brush / chop / pour …），
因为它们每一条都仍然先把物体拿起来。要只留纯搬运，按记录里的 `intent` 字段过滤。

`python scripts/verify_task_subsets.py` 独立复核分类**没看过**的三个量——实际有几只手腕在
物体上、脚的位移（计划书原话是"双脚保持"，而分类用的是 root）、窗口里物体到底动没动。
48 条抽样：手数一致率 t1 83% / t2 100% / t3 92% / t4 92%，脚位移中位
4.8 / 19.1 / 69.7 / 112.8 cm——30 cm 分界两侧分得干净。

## 增广：只有物体自转，±45°

`--aug {original,spin±20,spin±45}`。一条 clip 出 5 个变体,倍率 5×。

**只留自转。** 上游 `parallel_robot_retarget.py:generate_augmentation_configs` 给的是 6 个变体
——前/左/右各 0.2 m,加 ±45° 各配 0.2 m 横移。实测把平移全部否掉了:

interaction mesh 是差分坐标上的 Laplacian,**对整个场景的刚体变换不变**。所以你把物体水平推走,
求解器的回答是让机器人跟着走——root 跟随率 79–87%,和推多远无关。换到网络真正训练的坐标系里
(`dataset.canonicalize_qpos`,以机器人自己第一帧对中并对齐 yaw)看,0.2 m 的指令只剩 2.7 cm,
0.8 m 只剩 17 cm,而这 17 cm 是**距离**不是**方位**。推到真能改变方位的量级(闭环解出来要 2.57 m),
动作本身就不是那个动作了:抬脚 7.5 → 32.8 cm,脚底整段不沾地,踝抖动 +33%。

自转有用,是因为它不要求机器人跟随,而是要求机器人**站到别处去**。转物体等于转它的抓取点,
机器人必须绕过去才能同时够到两侧。canonical 坐标系里方位覆盖 44° → 76°。

**上限 45°。** 90° 时机器人第一步跨得像跨栏(单帧根位移超过 0.5 m)。±45 是渲染上还看得过去的边界。

衰减:`object_moving_frame_idx` 之前满量,之后按 `exp(-(t-idx)/25)`——手接触物体的那一刻起,
物体必须回到原始轨迹上,否则搬运的目标位置就被改写了。

配套三项(和增广一起开):

| 开关 | 治什么 | 效果 |
| --- | --- | --- |
| `--self-collision 0.005` | 肘/腕穿过胯(4 对) | −5.45 → +0.50 cm |
| `--stick-ramp 3` | 支撑脚标志翻转处的整身跳变 | 392 → 160 mrad,代价是脚底滑动 +11% |
| `--ankle-smooth 3` | 踝滚转帧间抖动 | 8.2° → 1.0° |

**未解:双脚碰撞盒仍重叠 1.7–2.2 cm。** 未增广数据里就有(−2.17 cm),不是增广引入的;上游从来
没开过自碰撞,所以全部轨迹都是在"允许自穿插"下解出来的(317 个 body 对里 15 对在穿插)。
三次尝试都失败——加 pair 会 infeasible(分离方向指向地下,脚盒只有 2 cm 厚,和地面下界硬冲突),
放宽 sticking 无关,二维线段间距约束只修好 3/6。要真解决得改几何:给每只脚一个竖直方向足够高的
碰撞代理,让最短分离方向天然水平。
