# 给 Codex：建议测什么

- `test_schema.py`：随机 20 条 carry/grail npz，键/形状/fps/contact 全 1
- `test_window.py`：用 acceptance/lib 自己的 FK 复算首/末帧掌心→proxy 盒面 ≤5 cm 的条数（claims 42/42）
- `test_pack.py`：dataset.build 到临时目录，train+test = 1166，stems 按物体实例不跨集
