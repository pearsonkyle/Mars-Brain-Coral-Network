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
| brain_coral | night | all | 38 | -0.69 | 28 | 0.0051 | 29 | 0.0017 | -0.21 | 17.94 | 181.3 |
| brain_coral | night | autumn | 8 | -0.43 | 6 | 0.2891 | 6 | 0.2891 | -0.32 | 19.48 | 185.2 |
| brain_coral | night | spring | 12 | -1.34 | 7 | 0.7744 | 9 | 0.146 | -0.11 | 4.07 | 175.1 |
| brain_coral | night | summer | 8 | -0.65 | 6 | 0.2891 | 5 | 0.7266 | -0.66 | 19.13 | 192.1 |
| brain_coral | night | winter | 10 | -1.03 | 9 | 0.0215 | 9 | 0.0215 | -0.17 | 17.91 | 180.3 |
| brain_coral | day | all | 67 | -0.17 | 38 | 0.3284 | 33 | 1.0 | +0.06 | 7.21 | 206.2 |
| brain_coral | day | autumn | 5 | -1.90 | 5 | 0.0625 | 5 | 0.0625 | -0.06 | 7.17 | 184.8 |
| brain_coral | day | spring | 32 | -0.15 | 17 | 0.8601 | 13 | 0.3771 | +0.11 | 15.96 | 203.7 |
| brain_coral | day | summer | 29 | -0.10 | 16 | 0.7111 | 14 | 1.0 | +0.04 | 7.17 | 208.7 |
| brain_coral | day | winter | 1 | +0.45 | 0 | 1.0 | 1 | 1.0 | +0.88 | 15.46 | 231.6 |
| brain_coral | predawn | all | 15 | -0.76 | 11 | 0.1185 | 11 | 0.1185 | -0.45 | 3.89 | 175.1 |
| brain_coral | predawn | spring | 10 | -2.42 | 7 | 0.3438 | 7 | 0.3438 | -0.35 | 3.82 | 174.6 |
| brain_coral | predawn | summer | 3 | -0.76 | 2 | 1.0 | 2 | 1.0 | -0.49 | 3.89 | 178.4 |
| brain_coral | predawn | winter | 2 | -0.59 | 2 | 0.5 | 2 | 0.5 | -0.33 | 3.71 | 170.8 |
| brain_coral | morning | all | 37 | -0.56 | 22 | 0.324 | 20 | 0.7428 | +0.07 | 6.86 | 196.6 |
| brain_coral | morning | autumn | 5 | -1.90 | 5 | 0.0625 | 5 | 0.0625 | -0.06 | 7.17 | 184.8 |
| brain_coral | morning | spring | 14 | +0.31 | 7 | 1.0 | 7 | 1.0 | +0.15 | 6.46 | 193.4 |
| brain_coral | morning | summer | 18 | -0.12 | 10 | 0.8145 | 8 | 0.8145 | +0.04 | 7.05 | 203.0 |
| brain_coral | afternoon | all | 30 | -0.11 | 16 | 0.8555 | 13 | 0.5847 | +0.02 | 17.26 | 231.0 |
| brain_coral | afternoon | spring | 18 | -0.15 | 10 | 0.8145 | 6 | 0.2379 | +0.02 | 17.29 | 228.5 |
| brain_coral | afternoon | summer | 11 | -0.10 | 6 | 1.0 | 6 | 1.0 | -0.02 | 17.32 | 239.2 |
| brain_coral | afternoon | winter | 1 | +0.45 | 0 | 1.0 | 1 | 1.0 | +0.88 | 15.46 | 231.6 |
| brain_coral | evening | all | 23 | -0.52 | 17 | 0.0347 | 18 | 0.0106 | -0.21 | 19.0 | 186.4 |
| brain_coral | evening | autumn | 8 | -0.43 | 6 | 0.2891 | 6 | 0.2891 | -0.32 | 19.48 | 185.2 |
| brain_coral | evening | spring | 2 | +0.97 | 0 | 0.5 | 2 | 0.5 | +1.36 | 18.32 | 189.0 |
| brain_coral | evening | summer | 5 | -0.53 | 4 | 0.375 | 3 | 1.0 | -1.18 | 19.43 | 193.8 |
| brain_coral | evening | winter | 8 | -1.37 | 7 | 0.0703 | 7 | 0.0703 | -0.06 | 17.94 | 181.7 |
| rejected | night | all | 16 | -0.39 | 14 | 0.0042 | 10 | 0.4545 | -0.29 | 12.59 | 181.6 |
| rejected | night | autumn | 5 | -0.45 | 4 | 0.375 | 3 | 1.0 | -0.48 | 19.49 | 190.2 |
| rejected | night | spring | 3 | -0.55 | 3 | 0.25 | 3 | 0.25 | -0.28 | 3.86 | 176.2 |
| rejected | night | summer | 4 | -0.64 | 3 | 0.625 | 3 | 0.625 | -0.20 | 12.12 | 181.1 |
| rejected | night | winter | 4 | -0.25 | 4 | 0.125 | 1 | 0.625 | -0.23 | 11.91 | 181.3 |
| rejected | day | all | 8 | -0.36 | 6 | 0.2891 | 6 | 0.2891 | +0.21 | 6.79 | 202.0 |
| rejected | day | spring | 5 | -0.08 | 3 | 1.0 | 4 | 0.375 | +0.13 | 6.09 | 195.3 |
| rejected | day | summer | 3 | -0.96 | 3 | 0.25 | 2 | 1.0 | +0.92 | 7.0 | 220.6 |
| rejected | predawn | all | 8 | -0.39 | 8 | 0.0078 | 7 | 0.0703 | -0.23 | 4.77 | 177.5 |
| rejected | predawn | autumn | 1 | -0.37 | 1 | 1.0 | 1 | 1.0 | -0.31 | 6.87 | 171.6 |
| rejected | predawn | spring | 3 | -0.55 | 3 | 0.25 | 3 | 0.25 | -0.28 | 3.86 | 176.2 |
| rejected | predawn | summer | 2 | -0.64 | 2 | 0.5 | 2 | 0.5 | -0.03 | 4.91 | 177.5 |
| rejected | predawn | winter | 2 | -0.17 | 2 | 0.5 | 1 | 1.0 | -0.04 | 4.32 | 180.5 |
| rejected | morning | all | 5 | -0.49 | 5 | 0.0625 | 5 | 0.0625 | +0.92 | 6.09 | 195.3 |
| rejected | morning | spring | 3 | -0.42 | 3 | 0.25 | 3 | 0.25 | +0.30 | 5.98 | 184.7 |
| rejected | morning | summer | 2 | -1.64 | 2 | 0.5 | 2 | 0.5 | +0.95 | 6.79 | 209.8 |
| rejected | afternoon | all | 3 | +0.09 | 1 | 1.0 | 1 | 1.0 | -0.09 | 17.77 | 225.4 |
| rejected | afternoon | spring | 2 | +0.96 | 0 | 0.5 | 1 | 1.0 | +0.02 | 17.99 | 215.3 |
| rejected | afternoon | summer | 1 | -0.31 | 1 | 1.0 | 0 | 1.0 | -0.46 | 17.77 | 233.0 |
| rejected | evening | all | 8 | -0.37 | 6 | 0.2891 | 3 | 0.7266 | -0.39 | 19.45 | 187.0 |
| rejected | evening | autumn | 4 | -0.58 | 3 | 0.625 | 2 | 1.0 | -0.59 | 19.53 | 191.2 |
| rejected | evening | summer | 2 | -0.43 | 1 | 1.0 | 1 | 1.0 | -0.36 | 19.41 | 193.4 |
| rejected | evening | winter | 2 | -0.27 | 2 | 0.5 | 0 | 0.5 | -0.29 | 18.43 | 181.9 |

## Per site

| site | kind | period | images | median inside - outside (K) | colder | below moved 2-3 km |
|---|---|---|---|---|---|---|
| Amazonis 40.6N 208.6E | brain_coral | day | 10 | -0.60 | 10 | 10 |
| Amazonis 40.6N 208.6E | brain_coral | night | 4 | -1.99 | 4 | 4 |
| Arcadia 39.2N 195.6E | brain_coral | day | 4 | -0.93 | 4 | 3 |
| Arcadia 39.2N 195.6E | brain_coral | night | 2 | -2.99 | 2 | 2 |
| Arcadia 39.4N 196.4E | brain_coral | day | 4 | -0.74 | 3 | 3 |
| Arcadia 39.4N 196.4E | brain_coral | night | 2 | -1.37 | 2 | 2 |
| Deuteronilus 39.3N 24.7E | brain_coral | day | 4 | +0.12 | 1 | 2 |
| Deuteronilus 39.3N 24.7E | brain_coral | night | 2 | +0.86 | 0 | 0 |
| Deuteronilus 40.0N 15.5E | brain_coral | day | 3 | +0.45 | 0 | 2 |
| Deuteronilus 40.0N 15.5E | brain_coral | night | 3 | +0.11 | 1 | 2 |
| Deuteronilus 40.4N 15.5E | brain_coral | day | 4 | -1.43 | 3 | 3 |
| Deuteronilus 40.4N 15.5E | brain_coral | night | 4 | -3.80 | 4 | 4 |
| Deuteronilus 41.0N 34.6E | brain_coral | day | 7 | -0.17 | 4 | 2 |
| Deuteronilus 41.0N 34.6E | brain_coral | night | 4 | -0.76 | 4 | 4 |
| Erebus Montes 40.1N 182.4E | brain_coral | day | 4 | -0.74 | 2 | 2 |
| Erebus Montes 40.1N 182.4E | brain_coral | night | 1 | -2.84 | 1 | 1 |
| Mamers Valles 37.1N 15.1E | brain_coral | day | 3 | -2.29 | 3 | 3 |
| Mamers Valles 37.1N 15.1E | brain_coral | night | 6 | +0.69 | 1 | 6 |
| Protonilus 41.5N 48.7E | brain_coral | day | 15 | +3.16 | 4 | 0 |
| Protonilus 41.5N 48.7E | brain_coral | night | 5 | -0.52 | 4 | 1 |
| Protonilus 42.1N 18.5E | brain_coral | day | 6 | -0.62 | 3 | 2 |
| Protonilus 42.1N 18.5E | brain_coral | night | 2 | -2.05 | 2 | 0 |
| Utopia 40.8N 99.5E | brain_coral | day | 3 | +0.79 | 1 | 1 |
| Utopia 40.8N 99.5E | brain_coral | night | 3 | -0.52 | 3 | 3 |
| Nilosyrtis 38.0N 75.6E | rejected | day | 1 | -0.31 | 1 | 0 |
| Nilosyrtis 38.0N 75.6E | rejected | night | 10 | -0.43 | 10 | 6 |
| Protonilus 40.9N 51.4E | rejected | day | 7 | -0.42 | 5 | 6 |
| Protonilus 40.9N 51.4E | rejected | night | 6 | -0.31 | 4 | 4 |

## Reading it

* With the sun down, brain coral is colder than matched ground around it: median -0.69 K, colder in 28 of 38 images (sign p 0.0051), and below the same comparison on ground 2-3 km away in 29 (p 0.0017). By site: colder at 9 of 12 sites.
* The rejected look-alike patches are colder at night too (-0.39 K, 14 of 16), but no more than ground 2-3 km away (10 of 16 below it, p 0.4545): only brain coral stands out from its surroundings.
* With the sun up, slope and facing matched, there is little difference: median -0.17 K, colder in 38 of 67 (p 0.3284); after registering each image to the DTM's insolation, -0.35 K, colder in 31 of 53 (p 0.2717). Matching on slope and facing takes out the illumination; what is left by day is small.
* Colder nights with similar days is what lower thermal inertia gives (finer, looser or more porous ground at the surface), with a higher albedo keeping the days from being warmer. Ice-cemented ground within the diurnal skin depth (a few centimetres) would do the opposite and hold more heat into the night. With the brighter CTX contrast in spring and summer (docs/FROST_CTX.md) this fits a dust or fine-grained mantle on brain coral; it does not test ice below the diurnal skin depth, which the seasonal wave (tens of centimetres) would.
* Through the year the night difference is there in every season with images; winter nights are the clearest (-1.03 K, 9 of 10 colder). The seasonal tables are thin (a few images per season and site), so a seasonal change of the difference is not measured.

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
- THEMIS pixels (100 m) are about the size of a tile (128 m): the buffer of one tile limits, but does not
  remove, mixing across the mask edge, which pulls differences toward zero.
