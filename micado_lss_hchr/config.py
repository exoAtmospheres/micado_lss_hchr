"""
micado_lss_hchr.config — Central path/config management.

All data roots are defined here. To use on a different machine, change
only the defaults below (or set the corresponding env variables).

Usage::
    from micado_lss_hchr.config import ProjectConfig
    cfg = ProjectConfig()          # uses defaults / env vars
    cfg = ProjectConfig(data_root="/my/data", case="aflep")
"""
import os
from pathlib import Path
from dataclasses import dataclass, field

_DEFAULT_DATA_ROOT       = "/volumes/dio/data2/ppalmabifani/micado_lss_hchr"
_DEFAULT_MISTHIC_CUBES   = "/volumes/dio/data2/ppalmabifani/misthic_cubes/NOCORO/v2_540ch_no_atm_disp_turb_tdn-1"
_DEFAULT_MICADO_INPUTS   = "/obs/ppalmabifani/micado/INPUTS"
_DEFAULT_MICADO_MISTHIC  = "/obs/ppalmabifani/micado/micado_misthic"


@dataclass
class CasePaths:
    """Resolved output paths for one science case (e.g. 'aflep').

    Attributes
    ----------
    root : Path
        Base directory for this case.
    intermediate : Path
        Intermediate pipeline products (FITS, HDF5, txt).
    plots : Path
        Diagnostic figures and publication plots.
    outputs : Path
        Final, publication-ready data products.
    """
    root: Path
    intermediate: Path = field(init=False)
    plots:        Path = field(init=False)
    outputs:      Path = field(init=False)

    def __post_init__(self):
        self.intermediate = self.root / "intermediate"
        self.plots        = self.root / "plots"
        self.outputs      = self.root / "outputs"

    def ensure_exists(self):
        """Create all subdirectories on disk if they do not yet exist."""
        for d in (self.intermediate, self.plots, self.outputs):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class ProjectConfig:
    """Top-level project configuration.

    Parameters
    ----------
    data_root : str or Path, optional
        Root for all generated data. Reads ``MICADO_DATA_ROOT`` env var.
    misthic_cubes : str or Path, optional
        Directory with MISTHIC simulated PSF cubes.
    micado_inputs : str or Path, optional
        Directory with MICADO instrument files (pupil, filters, …).
    micado_misthic_pkg : str or Path, optional
        Root of the micado_misthic Python package (for flux utilities).
    case : str
        Science-case label. Outputs go to ``<data_root>/<case>/``.
    """
    data_root:         Path = field(default_factory=lambda: Path(os.environ.get("MICADO_DATA_ROOT",      _DEFAULT_DATA_ROOT)))
    misthic_cubes:     Path = field(default_factory=lambda: Path(os.environ.get("MICADO_MISTHIC_CUBES",  _DEFAULT_MISTHIC_CUBES)))
    micado_inputs:     Path = field(default_factory=lambda: Path(os.environ.get("MICADO_INPUTS",         _DEFAULT_MICADO_INPUTS)))
    micado_misthic_pkg:Path = field(default_factory=lambda: Path(os.environ.get("MICADO_MISTHIC_PKG",    _DEFAULT_MICADO_MISTHIC)))
    case: str = "aflep"

    paths: CasePaths = field(init=False)

    def __post_init__(self):
        self.data_root          = Path(self.data_root)
        self.misthic_cubes      = Path(self.misthic_cubes)
        self.micado_inputs      = Path(self.micado_inputs)
        self.micado_misthic_pkg = Path(self.micado_misthic_pkg)
        self.paths = CasePaths(root=self.data_root / self.case)
        self.paths.ensure_exists()

    @property
    def telescope_pupil_file(self) -> Path:
        """Path to the ELT pupil FITS file."""
        return self.micado_inputs / "PUPIL" / "Pupil_ELT_v02.fits"

    @property
    def flux_data_dir(self) -> Path:
        """Directory with MICADO/MISTHIC flux calibration data."""
        return self.micado_misthic_pkg / "flux_data"

    def __repr__(self):
        return (
            f"ProjectConfig(case={self.case!r},\n"
            f"  data_root   = {self.data_root},\n"
            f"  intermediate= {self.paths.intermediate},\n"
            f"  plots       = {self.paths.plots},\n"
            f"  outputs     = {self.paths.outputs})"
        )
