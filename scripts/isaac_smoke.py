"""Headless smoke test: does the RTX renderer actually come up on this box.

Import succeeding proves the wheels are intact; it does not prove the renderer works.
That needs Vulkan + the NVIDIA ICD, which on this server lives at /etc/vulkan/icd.d/
rather than the usual /usr/share/vulkan/icd.d/ -- a layout Kit does not always find on
its own. So the point of this script is the SimulationApp construction, not the imports.
"""

import time

from isaacsim import SimulationApp

t0 = time.time()
app = SimulationApp({"headless": True})
print(f"SimulationApp up in {time.time() - t0:.1f}s", flush=True)

import carb  # noqa: E402  -- only importable once the app exists
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

settings = carb.settings.get_settings()
print("renderer :", settings.get("/renderer/active"), flush=True)

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
world.reset()
for _ in range(10):
    world.step(render=True)
print("stepped 10 frames with render=True", flush=True)
print("stage    :", omni.usd.get_context().get_stage().GetRootLayer().identifier, flush=True)

app.close()
print("SMOKE OK", flush=True)
