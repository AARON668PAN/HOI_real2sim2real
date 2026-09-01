# lib/ — Codex 自己的测量实现

供各阶段 `tests/test_independent.py` 复用，独立于 Claude 的 `draft_scripts/*_metrics.py`（不 import 它们）。
`acceptance/conftest.py` 已把本目录加进 sys.path，测试里直接 `import <module>`。
