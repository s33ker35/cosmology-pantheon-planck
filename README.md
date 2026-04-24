# Cosmology: Pantheon+ & Planck Validation

Chi-squared model fitting against the Pantheon+ Type Ia supernova dataset, cross-validated with Planck 2018 CMB constraints, with AIC model comparison across ΛCDM and extensions.

## Why it exists

Every cosmology textbook derives the Hubble equation but leaves the reader to trust that it fits real data. This script downloads real supernova distance moduli, fits Ω_m and H₀ via χ², and lets you see exactly where ΛCDM sits relative to competing models — no black box.

## What it does

- Downloads (or loads cached) the **Pantheon+ supernova catalogue** (~1700 SNe Ia)
- Fits ΛCDM, flat w-CDM, and open ΛCDM via chi-squared minimisation
- Overlays **Planck 2018** best-fit constraints
- Computes AIC and BIC for model comparison
- Produces publication-quality likelihood contour plots in (H₀, Ω_m) space

## Requirements

```bash
pip install numpy scipy matplotlib astropy pandas
```

## Usage

```bash
python cosmology_pantheon_planck.py
```

The script downloads the Pantheon+ catalogue on first run and caches it locally. Subsequent runs are offline. Results are displayed in a multi-panel matplotlib figure.

## License

MIT © 2026 s33ker35
