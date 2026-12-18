"""brainterrain: the numbers behind the brain coral terrain story, as a Python kit.

    from brainterrain import data, estimate
    images, env = data.load_results(), data.load_env()
    e = estimate.estimate(images, env, estimate.Options(maybe_weight=0.3))

Modules: ``rates`` (tiers, precision, rates by latitude), ``estimate`` (the site's "Your own estimate"),
``cells`` (cell spacing from a 2D spectrum), ``timeline`` (thaw history, ice-table depth and crack scale),
``data`` (published tables), ``components`` (the crater and climate packages this hub builds on),
``ice`` (distances, map rings and ice exposures), ``roughness`` (terrain-model roughness against lag),
``texture`` (tile facing, Hurst exponent, fake-patch null), ``frost`` (CTX placement, registration, shading and cast shadows, seasonal excess),
``themis`` (THEMIS PBT labels and pixels, frost points, times of day),
``marci`` (MRO ground track by latitude, forward binning of swath pixels),
``design`` (the shared comparison: slope x facing strata, edge buffer, matched difference, tests and rank correlation across sites).
"""

__version__ = "0.5.0"

__all__ = ["__version__"]
