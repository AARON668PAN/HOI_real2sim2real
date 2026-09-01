# 一个阶段长什么样（模板）

```
acceptance/stages/<stage>/
├── submission.json     Claude 写：做了什么、claims、怎么复核、已知问题、请求复核的点
├── assets/             Claude 的原始渲染/素材
├── tests/              Codex 写：test_reproduce.py / test_independent.py / test_facts.py
│                       每个 criterion 一个 test 函数，函数名 = criterion key
├── verify/results.json 测试自动写出：{key: {claimed, measured, tol, match, state}}
├── verdict.json        Codex 写：标准、复核、判定、返工项、for_leader
└── report.html         Codex 写：给领导的报告
```

`test_criteria_example.py` 是一个 test 的写法示例。共享 fixture 在 `acceptance/conftest.py`，
Codex 自己的指标实现放 `acceptance/lib/`。
