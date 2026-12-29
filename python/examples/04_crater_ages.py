"""Recompute the fresh-crater ages of Morgan et al. (2025) through the crater component (pip install "brainterrain[craters]")."""

from brainterrain import data
from brainterrain.ages import poisson_age, recompute_fresh_ages

for r in recompute_fresh_ages(data.load_story()):
    print(
        f"{r['region']:18s} {r['landform']:4s} published {r['age_ma']} Ma, ours {r['ours_ma']:.2f} Ma"
    )
# Your own count: 6 craters of 100 m to 1 km on 794 km2
med, lo, hi = poisson_age(6, 100, 1000, 794)
print(f"your count: {med:.2f} Ma ({lo:.2f}-{hi:.2f})")
