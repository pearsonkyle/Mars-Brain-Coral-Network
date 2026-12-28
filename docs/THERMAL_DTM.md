# THEMIS temperatures inside and outside brain coral at the terrain-model sites

Written by `story/thermal_dtm.py`; do not edit. Temperatures are THEMIS band-9 brightness temperatures
(PBT, 100 m) sampled at the 128 m tiles of `docs/TEXTURE.md`, compared inside minus outside within slope x
facing strata, tiles at the mask edge left out. Images in the global dust storms of Mars years 28 and 34
are left out of the tables (5 of 134).

`below moved 2-3 km` counts images whose difference is below the median of the same difference with the
mask moved 2 to 3 km (24 offsets, unrelated ground with the same pattern); `p` is the sign test on that count.
`night` is predawn and evening together (sun down: incidence 88 degrees or more); `day` is morning and afternoon.

| kind | period | season | images | median inside - outside (K) | colder | sign p | below moved 2-3 km | p | median moved 2-3 km (K) | local time | T outside (K) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brain_coral | night | all | 34 | -0.52 | 23 | 0.0576 | 23 | 0.0576 | -0.39 | 18.14 | 181.8 |
| brain_coral | night | autumn | 8 | -0.39 | 5 | 0.7266 | 6 | 0.2891 | -0.32 | 19.48 | 185.2 |
| brain_coral | night | spring | 10 | -0.28 | 5 | 1.0 | 6 | 0.7539 | -0.35 | 4.29 | 175.1 |
| brain_coral | night | summer | 7 | -0.53 | 5 | 0.4531 | 4 | 1.0 | -0.78 | 19.19 | 193.0 |
| brain_coral | night | winter | 9 | -0.77 | 8 | 0.0391 | 7 | 0.1797 | -0.21 | 17.91 | 181.4 |
| brain_coral | day | all | 57 | +0.11 | 28 | 1.0 | 22 | 0.1112 | +0.06 | 7.21 | 207.6 |
| brain_coral | day | autumn | 3 | -1.95 | 3 | 0.25 | 3 | 0.25 | -0.44 | 7.14 | 174.7 |
| brain_coral | day | spring | 28 | +0.46 | 13 | 0.8506 | 9 | 0.0872 | +0.15 | 16.22 | 207.1 |
| brain_coral | day | summer | 25 | +0.11 | 12 | 1.0 | 9 | 0.2295 | -0.02 | 7.17 | 208.0 |
| brain_coral | day | winter | 1 | +0.45 | 0 | 1.0 | 1 | 1.0 | +0.88 | 15.46 | 231.6 |
| brain_coral | predawn | all | 12 | -0.69 | 8 | 0.3877 | 8 | 0.3877 | -0.51 | 3.89 | 173.9 |
| brain_coral | predawn | spring | 8 | -1.90 | 5 | 0.7266 | 5 | 0.7266 | -0.67 | 4.07 | 173.9 |
| brain_coral | predawn | summer | 2 | +0.18 | 1 | 1.0 | 1 | 1.0 | -0.64 | 3.89 | 178.7 |
| brain_coral | predawn | winter | 2 | -0.59 | 2 | 0.5 | 2 | 0.5 | -0.34 | 3.71 | 170.8 |
| brain_coral | morning | all | 30 | +0.07 | 15 | 1.0 | 12 | 0.3616 | +0.10 | 6.88 | 195.8 |
| brain_coral | morning | autumn | 3 | -1.95 | 3 | 0.25 | 3 | 0.25 | -0.44 | 7.14 | 174.7 |
| brain_coral | morning | spring | 11 | +1.01 | 4 | 0.5488 | 4 | 0.5488 | +0.56 | 6.3 | 184.4 |
| brain_coral | morning | summer | 16 | +0.07 | 8 | 1.0 | 5 | 0.2101 | -0.07 | 7.07 | 202.5 |
| brain_coral | afternoon | all | 27 | +0.11 | 13 | 1.0 | 10 | 0.2478 | +0.06 | 17.32 | 231.3 |
| brain_coral | afternoon | spring | 17 | -0.12 | 9 | 1.0 | 5 | 0.1435 | +0.06 | 17.38 | 228.6 |
| brain_coral | afternoon | summer | 9 | +0.11 | 4 | 1.0 | 4 | 1.0 | -0.02 | 17.32 | 239.2 |
| brain_coral | afternoon | winter | 1 | +0.45 | 0 | 1.0 | 1 | 1.0 | +0.88 | 15.46 | 231.6 |
| brain_coral | evening | all | 22 | -0.52 | 15 | 0.1338 | 15 | 0.1338 | -0.21 | 19.04 | 186.6 |
| brain_coral | evening | autumn | 8 | -0.39 | 5 | 0.7266 | 6 | 0.2891 | -0.32 | 19.48 | 185.2 |
| brain_coral | evening | spring | 2 | +1.45 | 0 | 0.5 | 1 | 1.0 | +1.41 | 18.32 | 189.0 |
| brain_coral | evening | summer | 5 | -0.53 | 4 | 0.375 | 3 | 1.0 | -1.18 | 19.43 | 193.8 |
| brain_coral | evening | winter | 7 | -1.30 | 6 | 0.125 | 5 | 0.4531 | -0.12 | 17.97 | 182.0 |
| rejected | night | all | 16 | -0.38 | 14 | 0.0042 | 9 | 0.8036 | -0.28 | 12.59 | 181.6 |
| rejected | night | autumn | 5 | -0.46 | 4 | 0.375 | 2 | 1.0 | -0.48 | 19.49 | 190.2 |
| rejected | night | spring | 3 | -0.55 | 3 | 0.25 | 3 | 0.25 | -0.29 | 3.86 | 176.2 |
| rejected | night | summer | 4 | -0.49 | 3 | 0.625 | 3 | 0.625 | -0.21 | 12.12 | 181.1 |
| rejected | night | winter | 4 | -0.19 | 4 | 0.125 | 1 | 0.625 | -0.23 | 11.91 | 181.3 |
| rejected | day | all | 8 | -0.20 | 5 | 0.7266 | 5 | 0.7266 | +0.31 | 6.79 | 202.0 |
| rejected | day | spring | 5 | +0.18 | 2 | 1.0 | 3 | 1.0 | +0.15 | 6.09 | 195.3 |
| rejected | day | summer | 3 | -0.30 | 3 | 0.25 | 2 | 1.0 | +0.94 | 7.0 | 220.6 |
| rejected | predawn | all | 8 | -0.38 | 8 | 0.0078 | 7 | 0.0703 | -0.22 | 4.77 | 177.5 |
| rejected | predawn | autumn | 1 | -0.33 | 1 | 1.0 | 1 | 1.0 | -0.26 | 6.87 | 171.6 |
| rejected | predawn | spring | 3 | -0.55 | 3 | 0.25 | 3 | 0.25 | -0.29 | 3.86 | 176.2 |
| rejected | predawn | summer | 2 | -0.49 | 2 | 0.5 | 2 | 0.5 | -0.03 | 4.91 | 177.5 |
| rejected | predawn | winter | 2 | -0.10 | 2 | 0.5 | 1 | 1.0 | -0.08 | 4.32 | 180.5 |
| rejected | morning | all | 5 | -0.16 | 3 | 1.0 | 5 | 0.0625 | +0.94 | 6.09 | 195.3 |
| rejected | morning | spring | 3 | +0.18 | 1 | 1.0 | 3 | 0.25 | +0.46 | 5.98 | 184.7 |
| rejected | morning | summer | 2 | -0.59 | 2 | 0.5 | 2 | 0.5 | +1.10 | 6.79 | 209.8 |
| rejected | afternoon | all | 3 | -0.30 | 2 | 1.0 | 0 | 0.25 | -0.45 | 17.77 | 225.4 |
| rejected | afternoon | spring | 2 | -0.09 | 1 | 1.0 | 0 | 0.5 | -0.28 | 17.99 | 215.3 |
| rejected | afternoon | summer | 1 | -0.30 | 1 | 1.0 | 0 | 1.0 | -0.45 | 17.77 | 233.0 |
| rejected | evening | all | 8 | -0.37 | 6 | 0.2891 | 2 | 0.2891 | -0.39 | 19.45 | 187.0 |
| rejected | evening | autumn | 4 | -0.58 | 3 | 0.625 | 1 | 0.625 | -0.59 | 19.53 | 191.2 |
| rejected | evening | summer | 2 | -0.48 | 1 | 1.0 | 1 | 1.0 | -0.37 | 19.41 | 193.4 |
| rejected | evening | winter | 2 | -0.27 | 2 | 0.5 | 0 | 0.5 | -0.29 | 18.43 | 181.9 |

## Per site

| site | kind | period | images | median inside - outside (K) | colder | below moved 2-3 km |
|---|---|---|---|---|---|---|
| Amazonis 40.5N 193.4E | brain_coral | day | 10 | -0.60 | 10 | 10 |
| Amazonis 40.5N 193.4E | brain_coral | night | 4 | -1.99 | 4 | 4 |
| Arcadia 39.1N 192.9E | brain_coral | day | 4 | -0.74 | 3 | 3 |
| Arcadia 39.1N 192.9E | brain_coral | night | 2 | -1.37 | 2 | 2 |
| Arcadia 39.2N 195.6E | brain_coral | day | 4 | -0.93 | 4 | 3 |
| Arcadia 39.2N 195.6E | brain_coral | night | 2 | -2.99 | 2 | 2 |
| Deuteronilus 39.3N 24.7E | brain_coral | day | 4 | +0.11 | 1 | 2 |
| Deuteronilus 39.3N 24.7E | brain_coral | night | 2 | +0.86 | 0 | 0 |
| Deuteronilus 40.0N 15.5E | brain_coral | day | 3 | +0.45 | 0 | 2 |
| Deuteronilus 40.0N 15.5E | brain_coral | night | 3 | +0.11 | 1 | 2 |
| Deuteronilus 40.4N 15.5E | brain_coral | day | 4 | -1.43 | 3 | 3 |
| Deuteronilus 40.4N 15.5E | brain_coral | night | 4 | -3.80 | 4 | 4 |
| Deuteronilus 41.0N 34.6E | brain_coral | day | 7 | -0.17 | 4 | 2 |
| Deuteronilus 41.0N 34.6E | brain_coral | night | 4 | -0.76 | 4 | 4 |
| Erebus Montes 40.1N 182.4E | brain_coral | day | 4 | -0.74 | 2 | 2 |
| Erebus Montes 40.1N 182.4E | brain_coral | night | 1 | -2.84 | 1 | 1 |
| Mamers Valles 37.1N 15.1E | brain_coral | day | 3 | -0.81 | 3 | 2 |
| Mamers Valles 37.1N 15.1E | brain_coral | night | 6 | +1.19 | 0 | 4 |
| Protonilus 41.5N 48.7E | brain_coral | day | 15 | +3.13 | 4 | 0 |
| Protonilus 41.5N 48.7E | brain_coral | night | 5 | -0.51 | 4 | 1 |
| Protonilus 42.1N 18.5E | brain_coral | day | 6 | -0.62 | 3 | 2 |
| Protonilus 42.1N 18.5E | brain_coral | night | 2 | -2.05 | 2 | 0 |
| Utopia 40.8N 99.5E | brain_coral | day | 3 | +0.79 | 1 | 1 |
| Utopia 40.8N 99.5E | brain_coral | night | 3 | -0.52 | 3 | 3 |
| Nilosyrtis 38.0N 75.6E | rejected | day | 1 | -0.30 | 1 | 0 |
| Nilosyrtis 38.0N 75.6E | rejected | night | 10 | -0.43 | 10 | 5 |
| Protonilus 40.9N 51.4E | rejected | day | 7 | -0.16 | 4 | 5 |
| Protonilus 40.9N 51.4E | rejected | night | 6 | -0.23 | 4 | 4 |

## Reading it

* With the sun down, brain coral is colder than matched ground around it at 8 of 11 vetted sites: mean of the sites' medians -1.15 K, median -0.76 K (sign-flip p 0.0459, sign p 0.2266: suggestive). By image: median -0.52 K, colder in 23 of 34 (sign p 0.0576); below the same comparison on ground 2-3 km away in 23 (p 0.0576). Images of one site are not independent, so the site test is the one to quote.
* The rejected look-alike patches (no buffer: they are too small) are -0.38 K at night, colder in 14 of 16 images at 2 sites, and below ground 2-3 km away in 9 of 16 (p 0.8036). Two sites cannot separate look-alikes from brain coral.
* With the sun up there is no consistent difference: colder at 7 of 11 sites, mean -0.09 K (sign-flip p 0.8447); by image median +0.11 K, colder in 28 of 57 (p 1.0); after registering each image to the DTM's insolation, -0.27 K, colder in 24 of 45 (p 0.766).
* Colder nights with similar days is what lower thermal inertia gives (finer, looser or more porous ground at the surface), with a higher albedo keeping the days from being warmer. Ice-cemented ground within the diurnal skin depth (a few centimetres) would do the opposite and hold more heat into the night. With the brighter CTX contrast in spring and summer (docs/FROST_CTX.md) this fits a dust or fine-grained mantle on brain coral; it does not test ice below the diurnal skin depth, which the seasonal wave (tens of centimetres) would.
* Through the year: winter nights give -0.77 K (8 of 9 images colder, p 0.0391). The seasonal tables are thin (a few images per season and site), so a seasonal change of the difference is not measured.

## Frost points

Water frost point at 0.05, 0.1 and 0.2 Pa of vapour: 192.6, 196.9, 201.4 K (Murphy & Koop 2005); CO2 at 600 Pa: 147.7 K (James et al. 1992).
Coldest brain coral tile in any night image: 158.1 K. Night images whose outside median is below
the water frost point at 0.1 Pa: 38 of 40.
Nights cold enough for water frost are the rule and CO2 frost is never reached; whether frost forms depends
on the vapour, which THEMIS does not measure. A brightness difference in daytime images (CTX) at these
latitudes is therefore more likely a night frost that is gone by the afternoon, or none, than a cover.

## Not validated

- THEMIS geolocation is taken from the product. Day images registered to the DTM's insolation moved by a few
  hundred metres with no common direction, so the products' placement scatters by a few pixels. Night images
  cannot be registered that way; such scatter blurs the mask edge and pulls the night difference toward zero,
  so it is more likely too small than too large. The 300 m moved range is in the CSV per image.
- Brightness temperature is not kinetic temperature: emissivity is taken as 1 and the atmosphere is not removed.
- Dust is handled by flagging the global storms only; regional storms and the seasonal haze are not removed.
- Every number here is from images that cover 90% or more of a site's tiles. The CSV also lists
  images that cover 50% to 90% (column `coverage`); only the seasonal check in
  `docs/ICE_CHECKS_DTM.md` uses them, marked as such. `story/data/thermal_dtm_census.json` counts the dark
  observations over each site that the archive lists and those with a projected product.
- THEMIS pixels (100 m) are about the size of a tile (128 m): the buffer of one tile limits, but does not
  remove, mixing across the mask edge, which pulls differences toward zero.
