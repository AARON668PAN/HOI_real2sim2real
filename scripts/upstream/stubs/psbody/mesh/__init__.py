class Mesh:
    def __init__(self,*a,**k): pass
class MeshViewers:
    def __init__(self,*a,**k): raise RuntimeError("psbody.mesh is stubbed")
def __getattr__(name):
    def _d(*a,**k): raise RuntimeError(f"psbody.mesh.{name} is stubbed")
    return _d
