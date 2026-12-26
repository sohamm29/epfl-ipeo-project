import enum

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


class GlacierClasses(enum.IntEnum):
    """
    Enum Class depicting Mapping of Class to their Grayscale Value.
    """

    NA = 0
    ROCK = 64
    GLACIER = 127
    OCEAN = 254

    @property
    def color(self) -> str:
        """Return the matplotlib color assigned to this glacier class."""
        return {
            GlacierClasses.NA: "black",
            GlacierClasses.ROCK: "tan",
            GlacierClasses.GLACIER: "skyblue",
            GlacierClasses.OCEAN: "royalblue",
        }[self]

    @classmethod
    def to_class_indices(cls, mask: np.ndarray) -> np.ndarray:
        """
        Remap raw grayscale mask values {0, 64, 127, 254} to class indices {0, 1, 2, 3}.

        PyTorch's nn.CrossEntropyLoss requires target masks to contain contiguous integer
        channel indices in [0, num_classes - 1] (torch.long).
        """
        classes = sorted(cls)
        conditions = [mask == glacier_class.value for glacier_class in classes]
        choices = np.arange(len(classes), dtype=np.int64)
        return np.select(conditions, choices, default=-1)

    @classmethod
    def get_cmap(cls) -> ListedColormap:
        """Return a discrete colormap ordered by class grayscale value."""
        return ListedColormap([c.color for c in sorted(cls)])

    @classmethod
    def legend_handles(cls) -> list[Patch]:
        """Return matplotlib legend handles for all glacier classes."""
        return [Patch(color=c.color, label=c.name.title()) for c in sorted(cls)]


class RadarBand(enum.StrEnum):
    """
    Enum Class mapping satellite SAR mission IDs to their physical radar frequency band.

    - X-band (~3.1 cm): TSX, TDX (shallow penetration, high sensitivity to fine surface roughness)
    - C-band (~5.6 cm): ERS, ENVISAT, RSAT, S1 (moderate penetration, balanced terrain sensitivity)
    - L-band (~23.6 cm): PALSAR (deep snow/ice penetration, volume scattering, less surface clutter)
    """

    X = "X-band"
    C = "C-band"
    L = "L-band"

    @property
    def color(self) -> str:
        """Return the matplotlib color assigned to this radar band."""
        return {
            RadarBand.X: "steelblue",
            RadarBand.C: "darkorange",
            RadarBand.L: "seagreen",
        }[self]

    @classmethod
    def from_sensor(cls, sensor_name: str) -> "RadarBand":
        """Map a satellite sensor ID from the filename (e.g. 'TSX', 'TDX', 'PALSAR') to its RadarBand."""
        sensor_to_band = {
            "TSX": cls.X,
            "TDX": cls.X,
            "ERS": cls.C,
            "ENVISAT": cls.C,
            "RSAT": cls.C,
            "S1": cls.C,
            "PALSAR": cls.L,
        }
        key = sensor_name.upper()
        if key not in sensor_to_band:
            raise ValueError(f"Unknown satellite sensor ID '{sensor_name}'.")
        return sensor_to_band[key]
