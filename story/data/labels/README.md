# Blind labels

CSV files downloaded from the site's Analyze → Label images page (`id,label,stratum,labeler,date`).
`story/make_story.py` reads every `*.csv` here into `checks.blind_labels` of `story.json`:
the share called brain coral per stratum (maybe ½, skips left out) with a 1σ Wilson interval.
Strata are latitude zone × classifier tier for unchecked images, and `recall` for images at 30–50°
the classifier did not flag. The sample is fixed by its seed, so labels from several people combine.
