# 给 Codex：这个阶段建议至少测什么（worker 的建议，可不采纳）

对象：`acceptance/stages/grail_ik_pilot/submission.json`

- `test_reproduce.py`：按 submission.verify.commands 重跑 `draft_scripts/grail_ik_metrics.py`，A / IK v1 / IK v2 三个对象与 claims 逐项对上
- `test_independent.py`：用 `acceptance/lib/` 里 Codex 自己的 FK + box 几何重算掌心→表面距离与掌面夹角，不 import 我的脚本
- `test_facts.py`：核对"后半段不是够不到"（肩到 box 最近点 33–37 cm < 臂长 58 cm）和"v2 手部穿透 −7 cm"

写完删掉本文件或改成测试说明。
