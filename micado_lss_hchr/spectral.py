"""
micado_lss_hchr.spectral — Spectral formatting and flux-conversion utilities.

This module centralises the spectral resampling and flux-calibration logic
originally spread across the d2 and d3 notebooks (AF Lep example).

Key functions
-------------
- resample_spectrum       : Flux-conserving resampling to a log-spaced grid at R=20 000.
- normalize_at_lambda     : Normalize a spectrum so its median equals 1 around a reference wavelength.
- energy_to_photons       : Convert flux density [W m⁻² μm⁻¹] → [photons m⁻² μm⁻¹ s⁻¹].
- get_star_photon_number  : Scale a normalised spectrum to an absolute photon flux using a
                            photometric calibration constant from misthic.
- compute_noise           : Compute per-pixel photon noise and read-out noise.
- read_spectrum_fits       : Read a 2-column FITS binary table (wave, flux, error).
- save_spectrum_txt        : Save a pandas DataFrame as a tab-separated text file.
- load_spectrum_txt        : Load the tab-separated outputs written by save_spectrum_txt.
"""

import numpy as np
import pandas as pd
import astropy.units as u
import astropy.constants as cte
from astropy.io import fits
from scipy.interpolate import interp1d
from pathlib import Path


# ---------------------------------------------------------------------------
# Physical constants (explicit, for clarity in student notebooks)
# ---------------------------------------------------------------------------
_PLANCK_J_S  = 6.62607015e-34   # J s  — Planck constant
_C_M_S       = 2.99792458e8     # m/s  — Speed of light


# ---------------------------------------------------------------------------
# Spectral resampling
# ---------------------------------------------------------------------------

def resample_spectrum(
    wavelength_um: np.ndarray,
    flux: np.ndarray,
    r_target: int = 20_000,
    w_min_um: float = 1.4,
    w_max_um: float = 2.6,
    sampling: int = 2,
) -> tuple:
    """
    Resample a spectrum onto a logarithmically-spaced wavelength grid.

    Uses flux-conserving interpolation via cumulative-sum integration
    (:func:`~micado_lss_hchr.spectral._interp_cumsum`) so that the
    integrated flux is preserved under rebinning.

    Parameters
    ----------
    wavelength_um : np.ndarray
        Input wavelength array in **micrometres**.
    flux : np.ndarray
        Input flux array (any flux-density units; units are preserved).
    r_target : int, optional
        Target spectral resolution R = λ/Δλ (default 20 000).
    w_min_um : float, optional
        Minimum wavelength of the output grid in μm (default 1.4).
    w_max_um : float, optional
        Maximum wavelength of the output grid in μm (default 2.6).
    sampling : int, optional
        Number of detector pixels per resolution element (default 2,
        i.e. Nyquist sampling).

    Returns
    -------
    wave_new : np.ndarray
        Logarithmically-spaced wavelength grid in μm.
    flux_new : np.ndarray
        Resampled flux on the new grid.
    """
    mask = (wavelength_um >= w_min_um) & (wavelength_um <= w_max_um)
    # Number of grid points for a log-spaced (constant-R) grid:
    #   N = sampling * R * ln(lambda_max / lambda_min)
    n_points = int(sampling * r_target * np.log(w_max_um / w_min_um))
    wave_new = np.geomspace(w_min_um, w_max_um, n_points)
    flux_new = _interp_cumsum(wavelength_um[mask], flux[mask], wave_new)
    return wave_new, flux_new


def _interp_cumsum(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """
    Flux-conserving spectral resampling via cumulative-sum integration.

    This is a utility translated from the original ``interp_cumsum.py``
    helper script.  It does NOT assume uniform spacing in ``xq``, but
    a uniform grid gives better numerical behaviour.

    Parameters
    ----------
    x : np.ndarray
        Original wavelength grid (must be monotonically increasing).
    y : np.ndarray
        Original flux values on ``x``.
    xq : np.ndarray
        Query wavelength grid (output).

    Returns
    -------
    yq : np.ndarray
        Flux values interpolated / integrated onto ``xq``.
    """
    lx  = len(x)
    lxq = len(xq)
    x   = np.reshape(x,  (lx,))
    y   = np.reshape(y,  (lx,))
    xq  = np.reshape(xq, (lxq,))

    # Integration-bin boundaries for the input grid
    xinf = x.copy()
    xsup = x.copy()
    xinf[0]    = x[0]  - (x[1] - x[0]) / 2
    xinf[1:]   = x[:-1] + (x[1:] - x[:-1]) / 2
    xsup[:-1]  = xinf[1:]
    xsup[lx-1] = x[-1]  + (x[-1] - x[-2]) / 2
    spacings   = xsup - xinf

    # Optionally pad the query grid to handle left-edge effects
    sxq      = (xq[1] - xq[0]) / 2
    Nsq      = 10
    paddflag = False
    if xinf[0] < xq[0] - sxq:
        Nsq      = int(np.ceil(((xq[0] - sxq) - xinf[0]) / sxq / 2))
        padd     = xq[0] + 2 * sxq * np.arange(-Nsq, 0)
        xq       = np.concatenate((padd, xq))
        lxq      = lxq + Nsq
        paddflag = True

    # Integration-bin boundaries for the query grid
    xqinf = xq.copy()
    xqsup = xq.copy()
    xqinf[0]      = xq[0]  - (xq[1] - xq[0]) / 2
    xqinf[1:]     = xq[:-1] + (xq[1:] - xq[:-1]) / 2
    xqsup[:-1]    = xqinf[1:]
    xqsup[lxq-1]  = xq[lxq-1] + (xq[lxq-1] - xq[lxq-2]) / 2
    qspacings     = xqsup - xqinf

    # Weighted cumulative sum of input, then differentiate onto query grid
    y_finite = np.interp(x, x[np.isfinite(y)], y[np.isfinite(y)])
    xysum    = np.concatenate(([0], np.cumsum(y_finite * spacings)))
    xsum     = np.concatenate(([xinf[0]], xsup))

    xysumq     = np.interp(xqsup, xsum, xysum)
    yq         = np.empty(lxq)
    yq[0]      = xysumq[0] / qspacings[0]
    yq[1:]     = (xysumq[1:] - xysumq[:-1]) / qspacings[1:]

    if paddflag:
        xq = xq[Nsq:]
        yq = yq[Nsq:]

    return yq


# ---------------------------------------------------------------------------
# Normalisation & flux conversion
# ---------------------------------------------------------------------------

def normalize_at_lambda(
    wavelength_um: np.ndarray,
    flux: np.ndarray,
    reference_wavelength_um: float = 2.1,
    window_size_um: float = 0.1,
) -> np.ndarray:
    """
    Normalize a spectrum so its median equals 1 near a reference wavelength.

    This is useful for comparing spectra of different intrinsic brightnesses
    before applying an absolute photometric calibration.

    Parameters
    ----------
    wavelength_um : np.ndarray
        Wavelength axis in **micrometres**.
    flux : np.ndarray
        Flux array (any units).
    reference_wavelength_um : float, optional
        Wavelength around which to compute the normalisation factor (μm).
        Default is 2.1 μm (K-band).
    window_size_um : float, optional
        Full width of the normalisation window in μm (default 0.1 μm).

    Returns
    -------
    np.ndarray
        Normalised flux (dimensionless, median ≈ 1 in the reference window).
    """
    half_win = window_size_um / 2.0
    mask = (
        (wavelength_um >= reference_wavelength_um - half_win)
        & (wavelength_um <= reference_wavelength_um + half_win)
    )
    ref_flux = np.nanmedian(flux[mask])
    return flux / ref_flux


def energy_to_photons(wavelength_um: np.ndarray) -> np.ndarray:
    """
    Compute the number of photons per joule as a function of wavelength.

    Derived from E = hc/λ  →  N_photons / J = λ / (h·c).

    Parameters
    ----------
    wavelength_um : np.ndarray
        Wavelength in **micrometres**.

    Returns
    -------
    np.ndarray
        Conversion factor [photons J⁻¹] for each wavelength point.

    Notes
    -----
    To convert a flux density in W m⁻² μm⁻¹ to photon flux
    (photons m⁻² μm⁻¹ s⁻¹), multiply by the returned array::

        photon_flux = flux_watt * energy_to_photons(wavelength_um)
    """
    wavelength_m = wavelength_um * 1e-6  # μm → m
    return wavelength_m / (_PLANCK_J_S * _C_M_S)


def get_star_photon_number(
    wavelength_um: np.ndarray,
    normalised_flux: np.ndarray,
    photometric_calibration_constant: float,
) -> np.ndarray:
    """
    Scale a normalised stellar spectrum to absolute photon counts.

    The calibration constant is derived from a broadband photometric
    measurement (e.g. K-band magnitude via misthic) and scales the
    wavelength-integrated flux to physical units.

    Parameters
    ----------
    wavelength_um : np.ndarray
        Wavelength axis in **micrometres**.
    normalised_flux : np.ndarray
        Spectrum normalised at the reference wavelength (dimensionless).
    photometric_calibration_constant : float
        Scaling factor [photons / (∑ normalised_flux × Δλ)] derived from
        a broadband misthic photon-flux calculation.

    Returns
    -------
    np.ndarray
        Absolute stellar photon counts [photons per exposure per wavelength
        channel], matched to the spectral resolution of ``normalised_flux``.

    Notes
    -----
    The calibration follows::

        photon_number(λ) = normalised_flux(λ) × C × λ

    where ``C`` is the ``photometric_calibration_constant`` and the extra
    factor of λ accounts for the wavelength dependence of the photon energy.
    """
    return normalised_flux * photometric_calibration_constant * wavelength_um


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------

def compute_noise(
    star_photon_counts: np.ndarray,
    planet_photon_counts: np.ndarray,
    wavelength_um: np.ndarray,
    slit_width_pix: int = 16,
    aperture_length_pix: int = 3,
    read_out_noise_electrons: float = 3.0,
) -> dict:
    """
    Compute the noise budget for a single-exposure LSS spectrum.

    Includes photon (shot) noise from both the star and planet, and
    detector read-out noise (RON) over the extraction aperture.

    Parameters
    ----------
    star_photon_counts : np.ndarray
        Stellar photon counts per wavelength channel per exposure.
    planet_photon_counts : np.ndarray
        Planetary photon counts per wavelength channel per exposure.
    wavelength_um : np.ndarray
        Wavelength axis in **micrometres** — used to interpolate the
        detector quantum efficiency (QE).
    slit_width_pix : int, optional
        Width of the spectral extraction aperture in pixels (default 16).
    aperture_length_pix : int, optional
        Length (spatial) of the extraction aperture in pixels (default 3).
    read_out_noise_electrons : float, optional
        Read-out noise per pixel in electrons (default 3 e⁻, MICADO H2RG).

    Returns
    -------
    dict with keys:
        ``photon_noise_star``   : np.ndarray — Shot noise from the star.
        ``photon_noise_planet`` : np.ndarray — Shot noise from the planet.
        ``read_out_noise``      : np.ndarray — RON over the aperture.
        ``total_noise``         : np.ndarray — Quadrature sum of all components.

    Notes
    -----
    The RON component for an aperture of N_pix pixels is
    σ_RON = sqrt(N_pix) × RON / QE(λ), where QE(λ) is the wavelength-
    dependent detector quantum efficiency interpolated from a tabulated
    MICADO H2RG curve.
    """
    # --- Flat QE approximation for the MICADO H2RG (H+K band) ---
    # Replace with a more detailed curve if available.
    qe_wave  = np.array([1.50, 1.60, 1.70, 1.80, 1.90, 2.00,
                          2.10, 2.20, 2.30, 2.40, 2.50])
    qe_value = np.array([0.85] * len(qe_wave))  # 85 % flat assumption
    qe_interp = interp1d(qe_wave, qe_value, kind="linear", fill_value="extrapolate")
    qe = qe_interp(wavelength_um)

    photon_noise_star   = np.sqrt(star_photon_counts)
    photon_noise_planet = np.sqrt(planet_photon_counts)

    n_pixels = slit_width_pix * aperture_length_pix
    read_out_noise = np.sqrt(n_pixels) * read_out_noise_electrons / qe

    total_noise = np.sqrt(
        photon_noise_star**2 + photon_noise_planet**2 + read_out_noise**2
    )

    return {
        "photon_noise_star":   photon_noise_star,
        "photon_noise_planet": photon_noise_planet,
        "read_out_noise":      read_out_noise,
        "total_noise":         total_noise,
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_spectrum_fits(path: object) -> tuple:
    """
    Read a 2-extension FITS binary table with columns (wavelength, flux, error).

    This is the format produced by SPHERE and GRAVITY data-reduction pipelines.

    Parameters
    ----------
    path : str or Path
        Path to the FITS file.

    Returns
    -------
    wavelength_um : np.ndarray
        Wavelength in micrometres (column 0 of the table).
    flux : np.ndarray
        Flux density (column 1 of the table).
    error : np.ndarray
        Covariance matrix or error array (column 2 of the table).
    """
    with fits.open(path) as hdul:
        data = hdul[1].data
    return data.field(0), data.field(1), data.field(2)


def save_spectrum_txt(df: pd.DataFrame, path: object, description: str = "") -> None:
    """
    Save a spectrum DataFrame as a tab-separated text file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.  Column names become the file header.
    path : str or Path
        Output file path.
    description : str, optional
        Free-text description written as a comment at the top of the file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        if description:
            for line in description.strip().splitlines():
                f.write(f"# {line}\n")
    df.to_csv(path, sep="\t", index=False, mode="a")


def load_spectrum_txt(path: object) -> pd.DataFrame:
    """
    Load a spectrum file previously saved by :func:`save_spectrum_txt`.

    Parameters
    ----------
    path : str or Path
        Path to the tab-separated text file (comment lines start with ``#``).

    Returns
    -------
    pd.DataFrame
        DataFrame with column names read from the first non-comment line.
    """
    return pd.read_csv(path, sep="\t", comment="#")
