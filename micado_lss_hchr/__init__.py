"""
micado_lss_hchr
===============
MICADO Long-Slit Spectroscopy — High-Contrast High-Resolution pipeline.

Sub-modules
-----------
config          : Project-wide paths and configuration (start here).
slit_extraction : PSF-cube → 4-D LSS slit cube conversion.
spectral        : Spectral resampling, flux calibration, and noise model.
io              : FITS / HDF5 read-write helpers.
utils           : Geometrical utilities (RotatingRectangle, …).
"""

from micado_lss_hchr.config          import ProjectConfig
from micado_lss_hchr.slit_extraction import SlitObservations
from micado_lss_hchr.spectral        import (
    resample_spectrum,
    normalize_at_lambda,
    energy_to_photons,
    get_star_photon_number,
    compute_noise,
    read_spectrum_fits,
    save_spectrum_txt,
    load_spectrum_txt,
)
from micado_lss_hchr.io              import save_fits, load_fits, save_hdf5, load_hdf5
from micado_lss_hchr.utils           import RotatingRectangle

__version__ = "0.1.0"
__author__  = "P. Palma-Bifani"

from micado_lss_hchr.plotting import (
    plot_psf_overview,
    plot_slit_cube_sequence,
    plot_slit_stripe_mosaic,
)
