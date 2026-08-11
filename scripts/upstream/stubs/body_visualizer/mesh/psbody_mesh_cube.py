def __getattr__(name):
    def _die(*a, **k):
        raise RuntimeError("body_visualizer mesh helper is stubbed")
    return _die
