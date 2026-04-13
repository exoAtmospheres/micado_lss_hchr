# micado_lss_hchr

**MICADO Long-Slit Spectroscopy — High-Contrast / High-Resolution pipeline**

End-to-end simulation and data-reduction framework for the MICADO HCHR
observing mode on the ELT.  Developed at IPAG and designed for collaborative
research with students.

---

## Quick Start

```bash
# 1. Clone and install in editable mode (changes to .py files apply immediately)
git clone <repo-url> micado_lss_hchr
cd micado_lss_hchr
conda activate env_lss
pip install -e .

# 2. Open the first example notebook
jupyter lab examples/notebooks_aflepb/d2_spectral_formatting_aflep.ipynb
```

## Repository Layout

```
micado_lss_hchr/          ← Python package (importable after pip install -e .)
  __init__.py
  config.py               ← ALL paths live here — change once, works everywhere
  slit_extraction.py      ← MISTHIC cube → 4D LSS slit cube
  spectral.py             ← Spectral resampling, flux calibration, noise model
  io.py                   ← FITS / HDF5 read-write helpers
  utils.py                ← RotatingRectangle and geometric utilities

examples/
  notebooks_aflepb/       ← AF Lep b case (ignored by git — see .gitignore)
    d2_spectral_formatting_aflep.ipynb
    d3_flux_and_noise_aflep.ipynb
    d4_spectral_injection_aflep.ipynb

pyproject.toml            ← pip install -e . reads this
README.md
LICENSE
.gitignore
```

## Data Outputs

All outputs go to `/volumes/dio/data2/ppalmabifani/micado_lss_hchr/<case>/`:

| Sub-directory   | Contents |
|-----------------|----------|
| `intermediate/` | Spectra, PSF cubes, intermediate pipeline tables |
| `plots/`        | Diagnostic figures |
| `outputs/`      | Final, publication-ready data products |

Override the root path via the `MICADO_DATA_ROOT` environment variable.

## Pipeline Steps

| Notebook | Step | Description |
|----------|------|-------------|
| d2       | Spectral formatting | Build R=20 000 star+planet spectra |
| d3       | Flux & noise        | K-band calibration + noise budget  |
| d4       | Spectral injection  | Combine PSF cubes with spectra      |

## Dependencies

- `astropy`, `numpy`, `scipy`, `matplotlib`, `pandas`
- `h5py`, `dask[array]`, `configobj`
- `micado_misthic` (separate internal package)

## Author

P. Palma-Bifani — IPAG
