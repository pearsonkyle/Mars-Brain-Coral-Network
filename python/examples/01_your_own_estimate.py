"""How much does the latitude band depend on the choices behind it? (the site's Analyze, "Your own estimate")"""

from brainterrain import data
from brainterrain.estimate import Options, estimate

images, env = (
    data.load_results(),
    data.load_env(),
)  # downloads from GitHub; pass a folder to work offline
for label, o in [
    ("as published", Options()),
    ("maybe counts 0", Options(maybe_weight=0.0)),
    ("only checked images", Options(unvetted="zero")),
    ("flat ground only (slope <= 3 deg)", Options(slope_max=3.0)),
]:
    e = estimate(images, env, o)
    n, s = e.band["N"], e.band["S"]
    print(
        f"{label:36s} N {n[0]:.1f}-{n[1]:.1f}  S {abs(s[1]):.1f}-{abs(s[0]):.1f}  N/S {e.band_rate['N'] / e.band_rate['S']:.1f}x"
    )
