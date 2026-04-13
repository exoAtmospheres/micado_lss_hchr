"""
micado_lss_hchr.utils — General-purpose geometrical utilities.

Content
-------
- RotatingRectangle  : matplotlib Rectangle with a configurable pivot point.
- inject_spectra     : (stub) inject planet/star spectra into data cubes.
"""
import numpy as np
from matplotlib.patches import Rectangle


class RotatingRectangle(Rectangle):
    """
    A matplotlib Rectangle that rotates around an arbitrary pivot point.

    Inherits from :class:`matplotlib.patches.Rectangle` and adds the ability
    to specify the rotation centre as a relative offset from the rectangle's
    anchor corner (``xy``).

    Parameters
    ----------
    xy : tuple of float
        Lower-left corner of the rectangle (before rotation), in data units.
    width : float
        Width of the rectangle in data units.
    height : float
        Height of the rectangle in data units.
    rel_point_of_rot : array-like of shape (2,)
        Pivot point expressed as an offset from ``xy``, in data units.
        For example, ``[width/2, height/2]`` pivots around the centre.
    **kwargs
        Passed directly to :class:`~matplotlib.patches.Rectangle`.

    Attributes
    ----------
    rel_point_of_rot : np.ndarray
        Current pivot point.
    xy_center : np.ndarray
        Anchor corner of the rectangle (tracks ``xy`` under rotation).
    angle : float
        Current rotation angle in degrees (counter-clockwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from micado_lss_hchr.utils import RotatingRectangle
    >>> fig, ax = plt.subplots()
    >>> pivot = np.array([10.0, 20.0])  # rotate around centre
    >>> rec = RotatingRectangle((0, 0), width=20, height=40,
    ...                         rel_point_of_rot=pivot, angle=45,
    ...                         ec="orange", facecolor="none")
    >>> ax.add_patch(rec)
    """

    def __init__(self, xy, width, height, rel_point_of_rot, **kwargs):
        super().__init__(xy, width, height, **kwargs)
        self.rel_point_of_rot = np.asarray(rel_point_of_rot, dtype=float)
        self.xy_center = np.asarray(self.get_xy(), dtype=float)
        self.set_angle(self.angle)

    # ------------------------------------------------------------------
    # Internal rotation logic
    # ------------------------------------------------------------------

    def _apply_rotation(self):
        """Recompute the rectangle's anchor position after a rotation."""
        angle_rad = self.angle * np.pi / 180.0
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad),  np.cos(angle_rad)],
        ])
        # Shift the anchor so that rel_point_of_rot stays fixed in space
        shift = -rotation_matrix @ self.rel_point_of_rot
        self.set_xy(self.xy_center + shift)

    # ------------------------------------------------------------------
    # Public setters (each triggers _apply_rotation automatically)
    # ------------------------------------------------------------------

    def set_angle(self, angle: float):
        """
        Set the rotation angle.

        Parameters
        ----------
        angle : float
            Counter-clockwise rotation in degrees.
        """
        self.angle = angle
        self._apply_rotation()

    def set_rel_point_of_rot(self, rel_point_of_rot):
        """
        Change the pivot point.

        Parameters
        ----------
        rel_point_of_rot : array-like of shape (2,)
            New pivot, as an offset from ``xy`` in data units.
        """
        self.rel_point_of_rot = np.asarray(rel_point_of_rot, dtype=float)
        self._apply_rotation()

    def set_xy_center(self, xy):
        """
        Move the rectangle anchor without changing the rotation.

        Parameters
        ----------
        xy : array-like of shape (2,)
            New anchor (lower-left corner before rotation) in data units.
        """
        self.xy_center = np.asarray(xy, dtype=float)
        self._apply_rotation()


def inject_spectra():
    """
    Inject planet and star spectra into simulated data cubes.

    .. note::
        This is a placeholder — implementation is planned for a future
        pipeline step.

    Returns
    -------
    None
    """
    raise NotImplementedError(
        "inject_spectra() is not yet implemented. "
        "See the d4 spectral-injection notebook for the current workflow."
    )
