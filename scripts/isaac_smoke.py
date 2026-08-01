"""Headless smoke test: does the RTX renderer actually come up on this box.

Import succeeding proves the wheels are intact; it does not prove the renderer works.
That needs Vulkan and the NVIDIA ICD, which on gpu5090 lives at /etc/vulkan/icd.d/
rather than the usual /usr/share/vulkan/icd.d/. So the point here is the SimulationApp
construction and a render=True step, not the imports.

Note the print order: anything after app.close() does not run, because Kit tears the
process down inside it.
"""

import time

from isaacsim import SimulationApp

t0 = time.time()
app = SimulationApp({"headless": True})
print(f"SimulationApp up in {time.time() - t0:.1f}s", flush=True)

import carb  # noqa: E402  -- only importable once the app exists
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

print("graphics:", carb.settings.get_settings().get("/rtx/rendermode"), flush=True)

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
world.reset()
for _ in range(10):
    world.step(render=True)
print("stepped 10 frames with render=True", flush=True)
print("stage:", omni.usd.get_context().get_stage().GetRootLayer().identifier, flush=True)
print("SMOKE OK", flush=True)

app.close()
