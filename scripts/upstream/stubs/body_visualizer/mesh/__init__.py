"""body_visualizer 的占位实现：只用于把 SMPL 渲成图，我们要的是关节数值。
真包依赖 psbody.mesh，那个装起来很麻烦而且和这条流程无关。"""
def __getattr__(name):
    def _die(*a, **k):
        raise RuntimeError(f"body_visualizer.{name} is stubbed; visualisation unavailable")
    return _die
