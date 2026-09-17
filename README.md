# exoplanets

### TESS/Kepler transit-search toolkit — BLS pipeline, stellar validation, batch triage

A set of scripts for searching real TESS and Kepler light curves for
periodic planetary transits using Box Least Squares (BLS), triaging
candidates by eye, and checking whether a detected transit depth is
physically consistent with a planet rather than a background eclipsing
binary or grazing stellar companion.

## What's in here

| Script | Purpose |
|---|---|
| `exoplanet_bls_generic.py` | Full BLS transit search on a single target (Kepler or TESS), any TIC/KIC ID or name |
| `exoplanet_bls_count.py` | Batch BLS search across many targets, with a fixed period grid for consistent comparisons |
| `triage_rapide.py` | Quick visual triage — one full-cycle panel per star in a grid, to spot obvious variables/binaries before running the full 3-panel analysis on promising candidates only |
| `check_toi.py` | Cross-checks a candidate against the TESS Objects of Interest (TOI) catalog |
| `stellar_params.py` | Pulls host star radius/mass/effective temperature from the TIC catalog and computes the implied planet radius from a measured transit depth — flags depths too large to be planetary |
| `verifier_resultats.py` | Sanity-checks a results CSV |
| `trier_tous_secteurs.py` | Sorts/aggregates results across all TESS sectors processed so far |
| `fusionner.py` | Merges two versions of `resultats_candidats.csv` by TIC identifier (not line-by-line like Git would), used by the GitHub Actions workflow to combine progress from two overlapping runs without ever producing a Git conflict |
| `carte_galactique.py` | Plots scanned targets on a galactic map (see also the standalone [galactic-map](https://github.com/as9ardth0r/galactic-map) project) |

## Usage

```bash
pip install lightkurve numpy matplotlib pandas astroquery

# full analysis on one target
python3 exoplanet_bls_generic.py "Kepler-69"
python3 exoplanet_bls_generic.py "TIC 307210830" --mission TESS
python3 exoplanet_bls_generic.py "TIC 307210830" --mission TESS --period-min 1 --period-max 30

# quick visual triage across many candidates
python3 triage_rapide.py 110340485 89045042 146536983 64053673

# check whether a transit depth is planet-sized
python3 stellar_params.py 150284425
```

## Data

`all_targets_S*.csv` files are TESS target lists per sector (from the
mission's target lists). `resultats_S*.csv` and
`resultats_candidats.csv` are this project's own scan results,
accumulated sector by sector via the GitHub Actions workflow (merged
with `fusionner.py` to avoid Git conflicts on concurrent runs).

## Related project

The human-reviewed candidates from this pipeline feed into
[exoplanets-site](https://github.com/as9ardth0r/exoplanets-site), a
static site presenting the vetted results.

## License

MIT.
