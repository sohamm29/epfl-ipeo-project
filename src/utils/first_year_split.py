"""Split the test tiles into first-year and later tiles (extension 2a)."""

from datetime import date, timedelta
from pathlib import Path

Tile = tuple[Path, Path, int, int]


def get_glacier_date(tile: Tile) -> tuple[str, date]:
    """Return the glacier name and acquisition date encoded in a tile's image filename."""
    glacier_name, acquired = tile[0].stem.split("_")[:2]
    return glacier_name, date.fromisoformat(acquired)


def split_first_year(tiles: list[Tile], window_days: int = 365) -> tuple[list[int], list[int]]:
    """
    Split tile indices by acquisition date, separately for each glacier.

    Args:
        tiles: Tile entries ``(image_path, mask_path, top, left)`` from a ``GlacierDataset``.
        window_days: Days after a glacier's first acquisition that count as first year (inclusive).

    Returns:
        ``(first_year, later)``, two lists of indices into ``tiles``.
    """
    earliest: dict[str, date] = {}
    for tile in tiles:
        name, acquired = get_glacier_date(tile)
        if name not in earliest or acquired < earliest[name]:
            earliest[name] = acquired

    first_year: list[int] = []
    later: list[int] = []
    for i, tile in enumerate(tiles):
        name, acquired = get_glacier_date(tile)
        if acquired <= earliest[name] + timedelta(days=window_days):
            first_year.append(i)
        else:
            later.append(i)
    return first_year, later
