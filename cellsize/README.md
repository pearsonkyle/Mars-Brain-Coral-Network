# Brain coral wavelength

The dominant ridge-to-ridge spacing of brain coral in every HiRISE image confirmed by eye, measured
at full resolution from 2D Fourier spectra, and compared with latitude, elevation, SWIM ice and
region. Results and checks: [docs/CELLSIZE.md](../docs/CELLSIZE.md).

| File | What it does |
|---|---|
| `measure.py` | Wavelength of one patch (numpy only); tested in `tests/test_cellsize.py` |
| `windows.py` | Picks 256 m windows inside the classifier mask |
| `survey.py` | Downloads only those windows' JPEG 2000 packets and measures them (`results/windows.csv`) |
| `analyze.py` | Statistics, figures (`figures/`) and `docs/CELLSIZE.md` |
| `resolution.py` | Reads every 0.25 m window again, bins it 2×2 and 4×4, measures each (`results/resolution.csv`) |
| `data/vetted_env.csv` | SWIM ice and MOLA terrain at the image centres (from `story/sample_env.py`) |
| `data/hand_check.csv` | Ridge spacing counted by eye on 24 random windows |

```
python cellsize/survey.py --workers 4
python cellsize/resolution.py --workers 4   # about 30 min
python cellsize/analyze.py
```
