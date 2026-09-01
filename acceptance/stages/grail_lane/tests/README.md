# 给 Codex：这个阶段建议至少测什么（worker 的建议，可不采纳）

对象：`acceptance/stages/grail_lane/submission.json`

- `test_facts.py`：任取 ≥5 条 recon 用 SMPL-X 前向算站立脚趾 z，核对"地面偏 −0.10…−0.29 m"这一关键事实
- `test_independent.py`：用 `acceptance/lib/` 自己的实现重算 manifest 全部 2854 条的 pelvis_frac，核对可行率 0.994
- `test_reproduce.py`：重跑 `python -m retargeting.scripts.select_grail`，条数 2854 / 右手 2854 / 双手 137 对上

写完删掉本文件或改成测试说明。
