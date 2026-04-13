"""
micado_lss_hchr.io — I/O helpers for intermediate pipeline products.

Provides thin wrappers around FITS and HDF5 read/write so that notebooks
never need to repeat boilerplate I/O code and always write to the
project-managed output directories defined in ``config.ProjectConfig``.
"""

from pathlib import Path
import numpy as np
import h5py
import dask.array as da
from astropy.io import fits


def save_fits(array: np.ndarray, path, overwrite: bool = True, header=None) -> None:
    """
    Save a NumPy array as a FITS file.

    Parameters
    ----------
    array : np.ndarray
        Data to write.
    path : str or Path
        Destination file path.  Parent directories are created automatically.
    overwrite : bool, optional
        Whether to overwrite an existing file (default True).
    header : fits.Header, optional
        FITS header to attach to the primary HDU.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(str(path), array, header=header, overwrite=overwrite)
    print(f"[io] Saved FITS → {path}")


def load_fits(path) -> tuple:
    """
    Load the primary extension of a FITS file.

    Parameters
    ----------
    path : str or Path
        File to read.

    Returns
    -------
    data : np.ndarray
        Primary HDU data array.
    header : fits.Header
        Primary HDU header.
    """
    with fits.open(path) as hdul:
        return hdul[0].data, hdul[0].header


def save_hdf5(array, path, dataset_name: str = "arrs") -> None:
    """
    Save a (dask or numpy) array to an HDF5 file.

    Parameters
    ----------
    array : np.ndarray or dask.array.Array
        Data to write.
    path : str or Path
        Destination file path.
    dataset_name : str, optional
        HDF5 dataset name (default ``'arrs'``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.array(array) if hasattr(array, "compute") else array
    with h5py.File(path, "w") as f:
        f.create_dataset(dataset_name, data=data)
    print(f"[io] Saved HDF5 → {path}  (dataset: '{dataset_name}')")


def load_hdf5(path, dataset_name: str = "arrs") -> da.Array:
    """
    Load an HDF5 dataset as a lazy Dask array.

    Parameters
    ----------
    path : str or Path
        File to read.
    dataset_name : str, optional
        HDF5 dataset key (default ``'arrs'``).

    Returns
    -------
    dask.array.Array
        Lazily-loaded array — no data is read until ``.compute()`` is called.
    """
    f = h5py.File(path, "r")
    return da.from_array(f[dataset_name])
