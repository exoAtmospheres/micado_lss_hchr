"""
micado_lss_hchr.plotting — Diagnostic visualisation helpers.

Functions
---------
- plot_psf_overview        : Integrated PSF image + central spectral slice.
- plot_slit_cube_sequence  : Slit cubes at selected PA angles (wavelength vs slit length).
- plot_slit_stripe_mosaic  : Multi-PA stripe mosaic for star and planet.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib as mpl
from astropy.io import fits

mpl.rcParams.update({"font.size": 12})


def plot_psf_overview(
    fits_path,
    pixel_scale_mas=4.0,
    crop_pixels=231,
    wavelength_range_um=(1.5, 2.5),
    percentile_top=99,
    percentile_bottom=93,
    figsize=(5, 8),
    save_path=None,
):
    """
    Plot an overview of a MISTHIC PSF cube: integrated image + spectral slice.

    The top panel shows the spatially integrated (summed over wavelength) PSF.
    The bottom panel shows a vertical slice through the PSF centre as a function
    of wavelength — a preview of what MICADO would see at the detector.

    Parameters
    ----------
    fits_path : str or Path
        Path to the MISTHIC FITS cube (shape: n_channels × ny × nx).
    pixel_scale_mas : float, optional
        Pixel scale in mas/pixel (default 4.0 mas/pix for the MICADO 4mas mode).
    crop_pixels : int, optional
        Number of rows to crop from top and bottom of the spectral slice panel
        to zoom in on the central region (default 231).
    wavelength_range_um : tuple of float, optional
        (lambda_min, lambda_max) for the spectral-slice x-axis label (μm).
        Default (1.5, 2.5) μm.
    percentile_top : float, optional
        Colour scale upper limit percentile for the integrated-flux panel (default 99).
    percentile_bottom : float, optional
        Colour scale upper limit percentile for the spectral-slice panel (default 93).
    figsize : tuple, optional
        Figure size in inches (default (5, 8)).
    save_path : str or Path, optional
        If provided, saves the figure there.  The parent directory is created
        automatically if needed.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    with fits.open(fits_path) as hdul:
        data = hdul[0].data   # shape: (n_channels, ny, nx)

    # --- Top panel: integrated flux image ---
    img_integrated = np.sum(data, axis=0)
    half_fov_mas   = (data.shape[1] * pixel_scale_mas) / 2
    extent_top     = [-half_fov_mas, half_fov_mas, -half_fov_mas, half_fov_mas]

    # --- Bottom panel: central vertical slice ---
    center_x    = data.shape[2] // 2
    raw_slice   = data[:, :, center_x].T             # (ny, n_channels)
    img_slice   = raw_slice[crop_pixels:-crop_pixels, :]
    y_lim_mas   = (img_slice.shape[0] / 2) * pixel_scale_mas
    extent_bot  = [wavelength_range_um[0], wavelength_range_um[1], -y_lim_mas, y_lim_mas]

    fig = plt.figure(figsize=figsize)
    gs  = gridspec.GridSpec(2, 1, height_ratios=[2, 1], hspace=0.3)

    # Top plot
    ax1  = fig.add_subplot(gs[0])
    vmax1 = np.percentile(img_integrated, percentile_top)
    ax1.imshow(img_integrated, origin="lower", cmap="inferno",
               vmin=0, vmax=vmax1, aspect="auto", extent=extent_top)
    ax1.set_ylabel(r"$\Delta$ Dec (mas)")
    ax1.set_xlabel(r"$\Delta$ RA (mas)")
    ax1.text(0.02, 0.95, "Flux integrated over wavelengths",
             transform=ax1.transAxes, color="white", fontsize=11,
             fontweight="bold", va="top", ha="left",
             bbox=dict(facecolor="black", alpha=0.3, edgecolor="none"))

    # Bottom plot
    ax2   = fig.add_subplot(gs[1])
    vmax2 = np.percentile(img_slice, percentile_bottom)
    ax2.imshow(img_slice, origin="lower", cmap="inferno",
               vmin=0, vmax=vmax2, aspect="auto", extent=extent_bot)
    ax2.set_xlabel(r"Wavelength ($\mu$m)")
    ax2.set_ylabel(r"$\Delta$ Dec (mas)")
    ax2.text(0.02, 0.90, "Central vertical slice",
             transform=ax2.transAxes, color="white", fontsize=11,
             fontweight="bold", va="top", ha="left",
             bbox=dict(facecolor="black", alpha=0.3, edgecolor="none"))

    if save_path:
        from pathlib import Path
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")

    return fig


def plot_slit_cube_sequence(
    cube_slit_star,
    cube_slit_planet,
    exposure_indices=(0, 15, 29, 59),
    planet_contrast=1.5e-4,
    slit_col_idx=8,
    vmax=3e-5,
    cmap="YlGnBu_r",
    save_path=None,
):
    """
    Plot star and planet slit images at selected exposure (PA) indices.

    Each panel shows (wavelength axis vertical) × (slit length horizontal)
    for one PA angle.  The left column is the stellar slit; the right column
    is the planet slit, scaled by a contrast ratio.

    Parameters
    ----------
    cube_slit_star : array-like, shape (n_wave, n_exp, slit_len, slit_width)
        Normalised stellar slit cube (dask or numpy).
    cube_slit_planet : array-like, same shape
        Normalised planet slit cube.
    exposure_indices : tuple of int, optional
        Which exposure (PA angle) indices to plot (default (0, 15, 29, 59)).
    planet_contrast : float, optional
        Flux ratio F_planet / F_star to apply when displaying the planet image
        (default 1.5e-4).
    slit_col_idx : int, optional
        Which column (spatial pixel along slit width) to display (default 8,
        i.e. the central column of a 16-pix wide slit).
    vmax : float, optional
        Upper colour scale limit (default 3e-5).
    cmap : str, optional
        Matplotlib colourmap (default 'YlGnBu_r').
    save_path : str or Path, optional
        Where to save the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    n_plots = len(exposure_indices)
    fig     = plt.figure(figsize=(4 * n_plots, 3))
    gs_main = gridspec.GridSpec(1, n_plots, figure=fig)

    for col, i in enumerate(exposure_indices):
        gs_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[col],
                                                  width_ratios=[1, 1], wspace=0.05)
        ax1 = fig.add_subplot(gs_sub[0])
        ax2 = fig.add_subplot(gs_sub[1])

        star_img   = np.array(cube_slit_star[:, i, :, slit_col_idx])
        planet_img = np.array(cube_slit_planet[:, i, 150:-150, slit_col_idx]) * planet_contrast

        ax1.imshow(star_img,   vmin=0, vmax=vmax, origin="lower", cmap=cmap)
        ax2.imshow(planet_img, vmin=0, vmax=vmax, origin="lower", cmap=cmap)

        for ax in (ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")

        label = f"PA = {30 + i}°"
        ax1.set_title(label, fontsize=9)
        if col == 0:
            ax1.set_ylabel("Wavelength (channel index)", fontsize=9)

    fig.suptitle("Slit: wavelength (y) vs slit length (x)", y=1.01, fontsize=11)
    plt.tight_layout()

    if save_path:
        from pathlib import Path
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")

    return fig


def plot_slit_stripe_mosaic(
    cube_slit_star,
    cube_slit_planet,
    wavelengths_psf,
    wavelength_idx=0,
    n_stripes=10,
    n_pa_angles=60,
    planet_contrast=1.5e-4,
    slit_length=100,
    gap_width=1,
    big_gap_width=5,
    vmin=2e-6,
    vmax=2e-5,
    cmap="magma",
    figsize=(6, 5),
    save_path=None,
):
    """
    Mosaic of slit stripes (star | planet) at evenly-spaced PA angles.

    Builds a single image composed of alternating slit-width columns: the left
    half shows the stellar slit and the right half shows the planet slit, with
    a clear gap between the two groups.  Useful for a publication-quality
    figure showing the full PA coverage in one view.

    Parameters
    ----------
    cube_slit_star : array-like, shape (n_wave, n_exp, slit_len, slit_width)
        Normalised stellar slit cube.
    cube_slit_planet : array-like, same shape
        Normalised planet slit cube.
    wavelengths_psf : array-like
        Array of central wavelengths [μm] for each cube channel.
    wavelength_idx : int, optional
        Which wavelength channel to display (default 0 = λ_min).
    n_stripes : int, optional
        Number of PA-angle stripes to show (default 10).
    n_pa_angles : int, optional
        Total number of PA angles in the cube (default 60).
    planet_contrast : float, optional
        Contrast ratio to scale the planet image (default 1.5e-4).
    slit_length : int, optional
        Number of slit-length pixels shown per stripe (default 100).
    gap_width : int, optional
        Pixel-column gap between adjacent star stripes (default 1).
    big_gap_width : int, optional
        Pixel-column gap between star and planet groups (default 5).
    vmin, vmax : float, optional
        Colour scale limits.
    cmap : str, optional
        Matplotlib colourmap (default 'magma').
    figsize : tuple, optional
        Figure size in inches.
    save_path : str or Path, optional
        Where to save the figure.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    stripe_indices   = np.linspace(0, n_pa_angles - 1, n_stripes, dtype=int)
    strips_with_gaps = []

    # Star stripes
    for idx in stripe_indices:
        stripe = np.array(cube_slit_star[wavelength_idx, idx, :slit_length, :])
        strips_with_gaps.append(stripe)
        strips_with_gaps.append(np.full((slit_length, gap_width), np.nan))

    # Separator between star and planet groups
    strips_with_gaps.append(np.full((slit_length, big_gap_width), np.nan))

    # Planet stripes (trimmed + contrast-scaled)
    for idx in stripe_indices:
        stripe = np.array(cube_slit_planet[wavelength_idx, idx, 150:-150, :]) * planet_contrast
        # Crop or pad to slit_length rows
        if stripe.shape[0] > slit_length:
            stripe = stripe[:slit_length]
        strips_with_gaps.append(stripe)
        strips_with_gaps.append(np.full((slit_length, gap_width), np.nan))

    combined = np.concatenate(strips_with_gaps, axis=1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(combined, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    # PA angle labels below each stripe
    total_stripe_w = combined.shape[1] // (2 * n_stripes + 1)  # approximate
    stripe_w = 16 + gap_width
    planet_x_start = n_stripes * stripe_w + big_gap_width

    for j, idx in enumerate(stripe_indices):
        ax.text(j * stripe_w + 8, -5,
                f"{idx + 30}°", color="k", ha="center", fontsize=9)
        ax.text(planet_x_start + j * stripe_w + 8, -5,
                f"{idx + 30}°", color="k", ha="center", fontsize=9)

    # Group labels
    ax.text(n_stripes * stripe_w / 2, slit_length + 3,
            "★ Star", color="k", ha="center", fontsize=10, fontweight="bold")
    ax.text(planet_x_start + n_stripes * stripe_w / 2, slit_length + 3,
            "♃ Planet", color="darkred", ha="center", fontsize=10, fontweight="bold")

    lam = wavelengths_psf[wavelength_idx]
    ax.set_title(fr"$\lambda = {lam:.2f}\ \mu$m — Slit stripe mosaic", fontsize=11)
    ax.set_xlabel("Stripe (PA angle groups)")
    ax.set_ylabel("Slit length (pix)")

    plt.tight_layout()

    if save_path:
        from pathlib import Path
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")

    return fig, ax
