# 给 Codex：这个阶段建议至少测什么（worker 的建议，可不采纳）

对象：`acceptance/stages/waypoint_anchor/submission.json`

- `test_reproduce.py`：按 submission.verify.commands 在 py_limx 重跑 `draft_scripts/eval_anchor_ckpt.sh` 对 old / anchor5 / 选定 recipe 三个 ckpt（REPLACE=1），`heldout.log` 与 `anchor_resp_*.log` 的 MED 行与 claims 逐项对上（DDIM 固定种子 123，应逐位一致）。
- `test_independent.py`：用 `acceptance/lib/` 自己的 FK 从 `assets/<tag>/<task>/task_pass_fakebox_cube.npz` 的 `q_raw` 重算掌心点，与 `targets`（设计 anchor 上的抓握点）在 anchor 帧的距离；再算关节速度 `|Δq[7:38]|·30` 的逐帧最大值，核对 anchor 帧尖峰（anchor2/5 在 28/29、58/59、88/89 帧，窗口/三角变体无）。不 import 我的脚本。
- `test_facts.py`：核对目标函数事实——`HOI/model/process.py training_losses` 的 L1 对 anchor 无加权、`inpaint` 开关只在 recipe weights 里、`HOI/configs.py` 各 recipe 的权重与本文一致；老模型 held-out 上 `L_anchor` 0.096（`_anc_palm` 0.068）。

写完删掉本文件或改成测试说明。
