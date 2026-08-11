def __getattr__(n):
    def _d(*a,**k): raise RuntimeError("stub")
    return _d
