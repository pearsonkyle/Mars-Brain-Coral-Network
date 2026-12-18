"""When did the 40N ice table sit at the depth that cracks the ground into ~20 m polygons (Mellon et al. 2008)?"""

import json
import urllib.request

import numpy as np
from brainterrain import data
from brainterrain.timeline import polygon_scale

story = data.load_story()
# The climate model's 20 Myr history at 5 kyr steps (Mars-Liquid-Water-Climatology, pinned in components.py).
url = "https://raw.githubusercontent.com/pearsonkyle/Mars-Liquid-Water-Climatology/5e650be142e2ba895e767bc40adc44741bde9a4b/web/public/data/history.json"
with urllib.request.urlopen(url, timeout=60) as r:
    frames = json.load(r)["frames"]
t = np.array([f["t"] for f in frames], float)
obl = np.array([f["obl"] for f in frames], float)
for bias in (
    1.0,
    4.0,
    8.0,
):  # how many times too deep the model's ice is (8 at the Phoenix site)
    p = polygon_scale(story["ice_40N_by_obliquity"], t, obl, model_bias=bias)
    print(
        f"model ice {bias:.0f}x too deep: tilt {p['obliquity_range']}, last {p['last_kyr']} kyr, {p['share_20myr']:.0%} of 20 Myr"
    )
