"""torchsdf 的占位实现。它只被 grasp_generation 用到，而 sample.py 无条件 import 它。
真包要编译 CUDA 扩展，装不上；导航和交互都不碰它，所以只要 import 能过就行。
任何真调用都会炸，这是故意的 —— 别让它静默返回错值。"""
def _die(*a, **k):
    raise RuntimeError("torchsdf is stubbed; grasp generation is unavailable")
index_vertices_by_faces = compute_sdf = _die
class Meshes:
    def __init__(self,*a,**k): _die()
