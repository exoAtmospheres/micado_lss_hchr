"""
micado_lss_hchr.slit_extraction — MICADO LSS slit-observation pipeline.

This module provides the ``SlitObservations`` class, which converts
MISTHIC PSF datacubes into realistic MICADO Long-Slit Spectroscopy (LSS)
observations for the high-contrast / high-resolution (HCHR) mode.

The main class is built from two focused mixin classes:
- ``_SlitGeometry``  : all steps that depend on slit positions and rotations.
- ``_SlitPlotting``  : diagnostic visualisation routines.
"""

import sys
import glob
import numpy as np
import astropy.units as u
from astropy.io import fits
import dask.array as da
from configobj import ConfigObj
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from micado_lss_hchr.utils import RotatingRectangle

mpl.rcParams.update({"font.size": 12})


# ===========================================================================
# Geometry mixin
# ===========================================================================

class _SlitGeometry:
    """
    Mixin with slit-position and rotation helpers.

    All methods here operate on attributes set by ``SlitObservations.__init__``.
    """

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _slit_arc(
        self,
        img_center: list,
        radius: float,
        theta: float,
    ) -> tuple:
        """
        Compute the (x, y) centre of a slit along an arc around the star.

        The first slit position starts at the top of the star (i.e. north)
        and moves counter-clockwise as ``theta`` increases.

        Parameters
        ----------
        img_center : list of float
            [x0, y0] — centre of the image (star position) in pixels.
        radius : float
            Planet–star separation in pixels.
        theta : float
            Incremental angle in **radians** from the first slit position.

        Returns
        -------
        x_i, y_i : float
            Slit-centre pixel coordinates.
        """
        start = (90.0 + self.slit_start) * np.pi / 180.0
        x_0, y_0 = img_center[0], img_center[1]
        x_i = x_0 + radius * np.cos(start + theta)
        y_i = y_0 + radius * np.sin(start + theta)
        return x_i, y_i

    def _rotate_cube(
        self,
        data: np.ndarray,
        angle_deg: float,
        interpolation: str = "lanczos4",
        cyx=None,
    ) -> np.ndarray:
        """
        Rotate every wavelength slice of a 3-D cube (λ, x, y).

        Parameters
        ----------
        data : np.ndarray, shape (n_lambda, nx, ny)
            Input datacube.
        angle_deg : float
            Rotation angle in degrees (counter-clockwise).
        interpolation : str, optional
            Interpolation method forwarded to ``micado_misthic.imgproc``.
        cyx : tuple, optional
            Rotation centre (cy, cx); defaults to the image centre.

        Returns
        -------
        np.ndarray
            Rotated datacube, same shape as ``data``.
        """
        # micado_misthic is an external dependency — import here to avoid
        # a hard import-time failure if the package is not available.
        sys.path.insert(0, str(self._misthic_root))
        from micado_misthic.imgproc.imgproc import rotate_frame

        rotated = np.empty_like(data)
        for i in range(data.shape[0]):
            rotated[i] = rotate_frame(
                data[i], angle_deg, interpolation=interpolation, cyx=cyx
            )
        return rotated


# ===========================================================================
# Plotting mixin
# ===========================================================================

class _SlitPlotting:
    """Mixin with diagnostic visualisation routines."""

    def show_slit_positions(
        self,
        n_slit_plot: int = 20,
        v: list = None,
        cmap: str = "gnuplot2",
        figsize: tuple = (6, 6),
    ):
        """
        Plot the averaged PSF image with slit footprints overlaid.

        Parameters
        ----------
        n_slit_plot : int, optional
            Number of equally spaced slit positions to draw (default 20).
        v : list of two floats, optional
            ``[vmin, vmax]`` for the image colour scale (default ``[0, 0.01]``).
        cmap : str, optional
            Matplotlib colourmap name (default ``'gnuplot2'``).
        figsize : tuple, optional
            Figure size in inches (default ``(6, 6)``).

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        if v is None:
            v = [0, 0.01]

        with fits.open(self.files[0]) as hdul:
            data = hdul[0].data

        size_lmin = data.shape[1]
        len_data  = data.shape[1]
        d = size_lmin // 2
        data_resized = data[:, len_data//2 - d : len_data//2 + d,
                               len_data//2 - d : len_data//2 + d]

        x_min, x_max = -len_data/2 * self.pix_scale, len_data/2 * self.pix_scale
        y_min, y_max = x_min, x_max
        median_psf = np.mean(data_resized[:30], axis=0)

        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(
            median_psf,
            extent=(x_min, x_max, y_min, y_max),
            vmin=v[0],
            vmax=np.percentile(median_psf, 95),
            origin="lower",
            cmap=cmap,
        )

        img_center = [0.0, 0.0]
        step = max(1, self.nexp // n_slit_plot)
        for count in range(0, self.nexp, step):
            theta  = self.slit_delta * np.pi / 180 * count
            x, y   = self._slit_arc(img_center, self.central_radius, theta)
            pivot  = np.array(self.slit_dim_star) / 2
            label  = "Star slit" if count == 0 else None
            rect   = RotatingRectangle(
                (x, y),
                width=self.slit_dim_star[0] * self.pix_scale,
                height=self.slit_dim_star[1] * self.pix_scale,
                rel_point_of_rot=pivot,
                angle=0,
                ec="white",
                facecolor="none",
                alpha=0.6,
                label=label,
            )
            ax.add_patch(rect)
            ax.plot(x, y, marker=".", color="white", markersize=6)

        ax.set_xlabel(r"$\Delta \mathrm{RA}$ (mas)")
        ax.set_ylabel(r"$\Delta \mathrm{Dec}$ (mas)")
        ax.legend(loc="upper right", fontsize=9)
        return fig, ax


# ===========================================================================
# Main class
# ===========================================================================

class SlitObservations(_SlitGeometry, _SlitPlotting):
    """
    Convert MISTHIC PSF cubes into MICADO LSS 4-D slit-observation cubes.

    This class handles the full pupil-tracking (PT) observation mode in which
    the field rotates relative to the instrument during the exposure sequence.

    Parameters
    ----------
    path_cubes : str or Path
        Directory containing MISTHIC PSF cubes, organised as
        ``<path_cubes>/l=<wave>/<cube>.fits``.
    path_outputs : str or Path
        Directory where intermediate and final products are written.
    misthic_root : str or Path, optional
        Root directory of the ``micado_misthic`` package (needed only by
        ``_rotate_cube``).
    zenith : float, optional
        Zenith angle of the observation in degrees (default 0°).
    obs_mode : str, optional
        Observation strategy identifier (currently only ``'PT'`` is
        supported; default ``'PT'``).

    Attributes
    ----------
    path_cubes : Path
        PSF cube directory.
    path_outputs : Path
        Output directory.
    files : list of str
        Sorted list of turbulent PSF cube FITS paths.
    files_perfpsf : list of str
        Sorted list of perfect-PSF FITS paths (for normalisation).
    wavelengths_psf : np.ndarray
        Central wavelength [μm] of each PSF cube.
    zenith : float
        Zenith angle in degrees.
    obs_mode : str
        Observation mode string.
    """

    def __init__(
        self,
        path_cubes,
        path_outputs,
        misthic_root=None,
        zenith: float = 0.0,
        obs_mode: str = "PT",
    ):
        self.path_cubes   = str(path_cubes)
        self.path_outputs = str(path_outputs)
        self._misthic_root = str(misthic_root) if misthic_root else ""

        self.files        = sorted(glob.glob(self.path_cubes + "/l*/*cube.fits"))
        self.files_perfpsf = sorted(glob.glob(self.path_cubes + "/l*/*perfect_psf.fits"))

        # Extract wavelength from cube file paths
        wavelengths_lr = np.zeros(len(self.files))
        for i, f in enumerate(self.files):
            # Filename convention: …/l=<wave>/…cube.fits
            l_dir = [part for part in f.split("/") if part.startswith("l=")]
            if l_dir:
                wavelengths_lr[i] = float(l_dir[0][2:])
        self.wavelengths_psf = wavelengths_lr

        self.zenith   = zenith
        self.obs_mode = obs_mode
        print(f"[SlitObservations] zenith = {self.zenith}°, obs_mode = {self.obs_mode!r}")

    # ------------------------------------------------------------------
    # Instrument setup
    # ------------------------------------------------------------------

    def get_info(self) -> None:
        """
        Read MISTHIC instrument parameters from the .ini configuration file.

        Parses the config at the shortest wavelength and derives pixel scale,
        slit width and slit length from the detector and telescope geometry.

        Sets the following attributes
        ------------------------------
        tel_diameter : float
            ELT telescope diameter [m].
        l_min : float
            Shortest wavelength of the PSF grid [μm].
        diff_limit_ELT : astropy.Quantity
            1.22 λ/D diffraction limit [mas].
        detector_sampling : float
            Pixels per λ/D resolution element.
        detector_fov : float
            Full field of view in units of λ/D.
        pix_scale : astropy.Quantity
            Pixel scale [mas/pixel].
        slit_width : int
            Slit width [pixels].
        slit_length_full : float
            Full slit length [pixels].
        """
        ini_files = sorted(glob.glob(self.path_cubes + "/l=*/*.ini"))
        config    = ConfigObj(ini_files[0], configspec=ini_files[0])

        tel_diameter = float(config["simuconfig"]["tel_diameter"])

        # Parse wavelength from the ini file path
        l_dir = [p for p in ini_files[0].split("/") if p.startswith("l=")]
        l_min = float(l_dir[0][2:]) if l_dir else 1.5

        diff_limit_ELT = (
            1.22 * (l_min * u.um).to(u.m) / (tel_diameter * u.m) * 206_265_000
        )  # mas

        detector_sampling = float(config["detectorconfig"]["detector_sampling"])
        detector_fov      = float(config["detectorconfig"]["detector_fov"])
        pix_scale         = diff_limit_ELT / detector_sampling

        slit_width_mas   = 20      # mas — nominal MICADO slit
        slit_length_arcs = 15      # arcsec
        slit_width_pix   = int(slit_width_mas / pix_scale.value)

        print(f"  l_min            = {l_min} μm")
        print(f"  Tel. diameter    = {tel_diameter} m")
        print(f"  1.22 λ_min/D     = {diff_limit_ELT:.4f}")
        print(f"  Detector sampling= {detector_sampling} pix/(λ/D)")
        print(f"  Pixel scale      = {pix_scale:.4f}")
        print(f"  Slit width       = {slit_width_mas} mas = {slit_width_pix} pix")

        self.tel_diameter      = tel_diameter
        self.l_min             = l_min
        self.diff_limit_ELT    = diff_limit_ELT
        self.detector_sampling = detector_sampling
        self.detector_fov      = detector_fov
        self.pix_scale         = pix_scale
        self.slit_width        = slit_width_pix
        self.slit_length_full  = slit_length_arcs / pix_scale.value

    def set_slit_dimensions(
        self,
        slit_length_pix: int = 200,
        planet_slit_length_pix: int = 200,
    ) -> None:
        """
        Set the star and planet slit dimensions used for extraction.

        Parameters
        ----------
        slit_length_pix : int, optional
            Length of the stellar slit in pixels (default 200).
        planet_slit_length_pix : int, optional
            Length of the planet slit in pixels (default 200).
        """
        self.slit_dim_star   = [self.slit_width, slit_length_pix]
        self.slit_dim_planet = [self.slit_width, planet_slit_length_pix]

        ps = self.pix_scale.value
        print(f"  Star slit   : {self.slit_dim_star}  pix → {np.array(self.slit_dim_star) * ps} mas")
        print(f"  Planet slit : {self.slit_dim_planet} pix → {np.array(self.slit_dim_planet) * ps} mas")

    def check_slit_positions(
        self,
        central_radius: float = 105.0,
        exposure_time: int = 60,
        slit_start: float = 0.0,
        slit_delta: float = 1.0,
    ):
        """
        Plot one MISTHIC PSF frame with stellar slit footprints overlaid.

        This visualisation helps you verify that the slit correctly samples
        the region around the star as the field rotates.

        Parameters
        ----------
        central_radius : float, optional
            Star–planet separation in pixels (default 105 pix ≈ 217 mas).
        exposure_time : int, optional
            Number of turbulence frames summed per exposure (default 60).
        slit_start : float, optional
            Starting angle offset in degrees (default 0°).
        slit_delta : float, optional
            Angular step between successive slits in degrees (default 1°).

        Returns
        -------
        fig, ax : matplotlib Figure and Axes
        """
        self.central_radius = central_radius
        self.exposure_time  = exposure_time
        self.slit_start     = slit_start
        self.slit_delta     = slit_delta

        with fits.open(self.files[0]) as hdul:
            data = hdul[0].data
        size_lmin = data.shape[1]
        len_data  = data.shape[1]
        d = size_lmin // 2
        data_resized = data[:, len_data//2 - d : len_data//2 + d,
                               len_data//2 - d : len_data//2 + d]

        ps = self.pix_scale.value
        x_min, x_max = -len_data/2 * ps, len_data/2 * ps
        median_psf   = np.mean(data_resized[:30], axis=0)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(
            median_psf,
            extent=(x_min, x_max, x_min, x_max),
            vmin=0,
            vmax=np.percentile(median_psf, 95),
            origin="lower",
            cmap="magma",
        )

        count = 0
        img_center = [0.0, 0.0]
        for i in range(0, len(data_resized), exposure_time):
            theta = (slit_delta * np.pi / 180) * count
            x, y  = self._slit_arc(img_center, central_radius, theta)
            pivot = np.array(self.slit_dim_star, dtype=float) / 2
            label = "Star slit" if count == 0 else None
            rect  = RotatingRectangle(
                (x, y),
                width=self.slit_dim_star[0] * ps,
                height=self.slit_dim_star[1] * ps,
                rel_point_of_rot=pivot,
                angle=0,
                ec="white",
                facecolor="none",
                alpha=0.6,
                label=label,
            )
            ax.add_patch(rect)
            ax.plot(x, y, marker=".", color="white", markersize=6)
            count += 1

        # Planet slit (centred)
        planet_rect = Rectangle(
            (img_center[0] - self.slit_dim_planet[0]/2 * ps,
             img_center[1] - self.slit_dim_star[1]/2  * ps),
            width=self.slit_dim_planet[0] * ps,
            height=self.slit_dim_star[1]  * ps,
            ec="black",
            facecolor="none",
            alpha=1.0,
            linestyle="-",
            label="Planet slit",
        )
        ax.add_patch(planet_rect)

        ax.set_xlabel(r"$\Delta \mathrm{RA}$ (mas)")
        ax.set_ylabel(r"$\Delta \mathrm{Dec}$ (mas)")
        ax.legend(loc="upper right", fontsize=9)

        self.nexp = count
        return fig, ax

    # ------------------------------------------------------------------
    # Normalization and extraction
    # ------------------------------------------------------------------

    def calculate_perfect_normalization(self) -> np.ndarray:
        """
        Compute perfect-PSF normalisation factors for each wavelength.

        Each MISTHIC turbulent PSF is normalised by the integrated flux
        of the corresponding perfect (diffraction-limited) PSF so that
        the extracted spectra represent physically meaningful fractional
        fluxes.

        Returns
        -------
        normalization_list : np.ndarray, shape (n_wavelengths,)
            Normalisation factor for each wavelength channel.
        """
        normalization_list = np.ones(len(self.files))
        for i, _ in enumerate(self.files):
            with fits.open(self.files_perfpsf[i]) as hdul:
                perf_psf = hdul[0].data
            normalization_list[i] = np.sum(perf_psf)
        return normalization_list

    def extract_slit_positions(
        self,
    ) -> tuple:
        """
        Extract stellar and planetary 2-D slit spectra for all exposures.

        Iterates over all wavelength channels and exposure time steps,
        crops the slit footprints from the (optionally resized) PSF frames,
        and collapses the slit width by summing along the spatial axis.

        Returns
        -------
        cube_slit_star : dask.array.Array, shape (n_wave, n_exp, slit_len, slit_width)
            Normalised stellar slit data for each wavelength and exposure.
        cube_slit_planet : dask.array.Array, same shape
            Normalised planetary slit data.
        """
        n_wave    = len(self.files)
        n_exp     = self.nexp
        sl, sw    = self.slit_dim_star[1],   self.slit_dim_star[0]
        pl, pw    = self.slit_dim_planet[1],  self.slit_dim_planet[0]

        cube_slit_star   = da.full((n_wave, n_exp, sl, sw), np.nan)
        cube_slit_planet = da.full((n_wave, n_exp, pl, pw), np.nan)

        normalization_list = self.calculate_perfect_normalization()

        with fits.open(self.files[0]) as hdul:
            len_data_0 = hdul[0].data.shape[1]

        for wave_idx, cube_path in enumerate(self.files):
            with fits.open(cube_path) as hdul:
                data = hdul[0].data
            len_data = data.shape[1]

            # Resize all wavelength frames to the same spatial extent as λ_min
            d_off      = (len_data - len_data_0) // 2
            data_rsz   = data[:, d_off : d_off + len_data_0,
                                  d_off : d_off + len_data_0]

            img_center = [data_rsz.shape[1] // 2, data_rsz.shape[2] // 2]
            norm_fac   = normalization_list[wave_idx]

            count = 0
            for t_start in range(0, data_rsz.shape[0], self.exposure_time):
                frame = (
                    np.sum(data_rsz[t_start : t_start + self.exposure_time], axis=0)
                    / norm_fac
                )

                theta = (self.slit_delta * np.pi / 180) * count
                x, y  = self._slit_arc(img_center, self.central_radius, theta)
                x, y  = int(round(x)), int(round(y))

                hs, hw = sl // 2, sw // 2
                slit_2d = frame[y - hs : y + hs, x - hw : x + hw]
                # Collapse the slit width — sum spatially, then tile back
                slit_1d = np.nansum(slit_2d, axis=1)[:, np.newaxis]
                slit_2d_rep = np.tile(slit_1d / sw, (1, sw))
                cube_slit_star[wave_idx, count] = slit_2d_rep

                hp, pp = pl // 2, pw // 2
                cx, cy = img_center
                slit_pl_2d = frame[cy - hp : cy + hp, cx - pp : cx + pp]
                slit_pl_1d = np.nansum(slit_pl_2d, axis=1)[:, np.newaxis]
                slit_pl_rep = np.tile(slit_pl_1d / pw, (1, pw))
                cube_slit_planet[wave_idx, count] = slit_pl_rep

                count += 1

        return cube_slit_star, cube_slit_planet
