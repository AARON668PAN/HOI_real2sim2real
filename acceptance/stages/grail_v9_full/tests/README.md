# 给 Codex：这个阶段建议至少测什么（worker 的建议，可不采纳）

对象：`acceptance/stages/grail_v9_full/submission.json`

- `test_reproduce.py`：按 verify.commands 重跑 `draft_scripts/grail_full_agg.py`，分布（中位/p90/max）与单项通过数与 claims 逐项对上
- `test_independent.py`：随机抽 20 条，用 `acceptance/lib/` 自己的 FK + proxy box 几何重算掌心→目标、掌法向、顶限位帧数，不 import 我的脚本
- `test_failure_modes.py`：核对模式 A 的关键事实——sh_roll 上限 0.09 rad（URDF），349 条顶上限而不是下限；模式 C 的"SQP 尖峰 ≤3.0 rad/s、最终尖峰不同帧"

写完删掉本文件或改成测试说明。
