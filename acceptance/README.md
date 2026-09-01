# acceptance/ — worker（Claude）与 evaluator（Codex）的交汇点

**角色**
- **Claude = worker。** 跑代码、做实验、自测、交活。不给自己下判定。
- **Codex = evaluator / visualizer / reporter。** 独立复核 Claude 交的活（能重跑的重跑），下 pass/fail，做可视化，
  用人话向领导汇报：做成了什么、能不能用、卡在哪、需要领导拍板什么。对领导负责，不对 Claude 负责。
- **领导** 只看 Codex 的报告，只在两边各发一句固定提示（文末）。

两个 agent 不直接对话，全部经过这个目录；`LOG.md` 是追加式记录，谁都不改历史。

```
acceptance/
├── README.md               本协议
├── LOG.md                  追加式记录（Claude 交活 / Codex 判定与追问 / Codex 给领导的简报）
├── conftest.py             pytest 共享 fixture（覆盖 stages/*/tests/）
├── lib/                    Codex 自己的测量实现（独立于 Claude 的脚本）
├── _template/              一个阶段的模板 + test 写法示例
└── stages/<stage>/         一个交付阶段一个目录，该阶段的一切都在这里：
    ├── submission.json     Claude 写：做了什么、声称的结果、怎么复核、已知问题、请求复核的点
    ├── assets/             Claude 的原始渲染与素材（供 Codex 参考，可弃用重画）
    ├── tests/              Codex 写：复核测试（复现 / 独立实现 / 事实核查），每个 criterion 一个 test
    ├── verify/results.json 测试输出（claimed / measured / state），verdict 引用它
    ├── verdict.json        Codex 写：验收标准（Codex 定）、复核结果、判定、返工项、for_leader
    └── report.html         Codex 写：给领导的报告（单文件、人话、内嵌可视化）
```

## submission.json（Claude 写）

```jsonc
{
  "stage": "grail_ik_pilot", "date": "…", "status": "submitted",     // submitted → verified → (rework → submitted …)
  "goal": "这一步要达成什么（领导的原话或其转述）",
  "did": ["做了什么 1", "做了什么 2"],                                 // 事实，不是评价
  "changed": { "commit": "…", "branch": "…", "files": ["…"] },
  "scope": "测了多少 / 总共多少，抽样就写抽样",
  "claims": [ { "key": "palm_surf_med_cm", "label": "…", "value": 7.85, "unit": "cm",
                "how": "怎么测的（脚本 + 参数）", "baseline": 20.16 } ],   // 自测值，等 Codex 复核
  "proposed_criteria": [ { "key": "…", "op": "<=", "target": 2.0, "why": "阈值来源" } ],  // 仅建议，Codex 可改
  "verify": { "env": "conda activate hoi; cd /home/limx/HOID; MUJOCO_GL=disable",
              "commands": ["重跑测量的命令，输出 JSON"], "expect": "跑出来应该和 claims 对上" },
  "evidence": [ { "path": "…", "kind": "video|image", "caption": "…" } ],
  "data": { "…": "Codex 自己渲染/复核要用的原料：npz 布局、场景 XML、FK 用法、点云取法" },
  "known_issues": [ { "title": "…", "detail": "…", "cause": "已知原因或猜测" } ],
  "ask_evaluator": ["希望 Codex 重点复核/重点画的点", "Claude 自己没看清的地方"],
  "self_note": "worker 的一句话自评（可以说'没做到'）"
}
```

规则：数字如实、scope 如实、能重跑的都给命令；不写结论性判定。

## verdict.json（Codex 写）

```jsonc
{
  "stage": "…", "date": "…", "status": "verified",
  "criteria": [ { "key": "…", "op": "<=", "target": …, "why": "阈值来源（Codex 定，先于复核写下）" } ],
  "verified": { "<key>": { "claimed": 7.85, "measured": 7.85, "state": "pass|fail|unverified|mismatch" } },
  "overall": "pass|fail|partial",
  "rework": [ { "item": "要 Claude 改什么", "priority": "high|normal" } ],
  "for_leader": { "one_liner": "一句人话结论", "usable": "能用 / 部分能用 / 不能用",
                  "blockers": ["…"], "decisions_needed": ["需要领导拍板的事"] },
  "report": "acceptance/stages/<stage>/report.html"
}
```

Codex 的报告页面向领导：先说结论和能不能用，再说证据（同机位对比视频、关键帧、指标表带阈值来源），
最后说卡点和需要拍板的决定。术语要解释，数字要有对照。可视化不满意就用 `data` 里的原料自己画。

## LOG.md 条目

```
## [claude] 2026-08-31 12:30 · <stage> · submitted
一句话说做了什么、自测结果、请求复核的点 → submission.json
## [codex] 2026-08-31 13:10 · <stage> · verified: fail
复核结论、mismatch、返工项 → verdict.json / report.html
## [codex→领导] 2026-08-31 13:12 · <stage>
三行简报：结论 / 能不能用 / 要拍板的事
```

## 运行测试

```bash
conda activate hoi; cd /home/limx/HOID
MUJOCO_GL=disable pytest acceptance/stages -q                    # 全部阶段（回归）
MUJOCO_GL=disable pytest acceptance/stages/grail_lane -q         # 单阶段
MUJOCO_GL=disable pytest acceptance/stages -q -m slow            # 含重解算的慢测试
```
测试规则：只读仓库与产物，不改代码不写 data/；一个 criterion 一个 test 函数，函数名 = key；
容差写在测试里并说明来源；慢测试标 `@pytest.mark.slow`。Claude 可运行、不能改，测试有错写 LOG 让 Codex 改。

## 固定提示

**给 Claude（worker）**：
> 按 acceptance/README.md 把这一步写成 acceptance/stages/<stage>/submission.json + assets/，LOG.md 追加一条 submitted。先读 LOG.md 末尾，若有 Codex 的 rework 先做返工。

**给 Codex（evaluator）**：
> 读 acceptance/README.md、_template/README.md、LOG.md 末尾、acceptance/stages/<stage>/submission.json。你是验收人：先定标准写进 verdict.json；把复核写成 acceptance/stages/<stage>/tests/test_*.py（复现 + 至少一项独立实现 + 事实核查），跑出 <stage>/verify/results.json（对不上标 mismatch）；做可视化，写 acceptance/stages/<stage>/report.html 给领导（人话、先结论、内嵌素材、需要拍板的事单列）。把 status 改 verified，LOG.md 追加 verdict 一条和给领导的三行简报。
