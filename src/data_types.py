import enum
from matplotlib.colors import ListedColormap, BoundaryNorm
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
        return {
            GlacierClasses.NA: "black",
            GlacierClasses.ROCK: "tan",
            GlacierClasses.GLACIER: "skyblue",
            GlacierClasses.OCEAN: "royalblue",
        }[self]

    @classmethod
    def get_cmap(cls) -> ListedColormap:
        return ListedColormap([c.color for c in GlacierClasses])

    @classmethod
    def legend_handles(cls) -> list[Patch]:
        return [Patch(color=c.color, label=c.name.title()) for c in sorted(cls)]