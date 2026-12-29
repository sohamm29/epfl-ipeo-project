"""Split the test tiles into fine-tuning, validation and evaluation tiles (extension 2a)."""

from datetime import date, timedelta
from pathlib import Path

Tile = tuple[Path, Path, int, int]

# Number of first-year acquisition dates held back for validation, per glacier (about 20% of the tiles)
VALID_DATES_PER_GLACIER = {"COL": 3, "Mapple": 2}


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


def split_train_valid(
    tiles: list[Tile],
    first_year_idx: list[int],
    valid_dates_per_glacier: dict[str, int] = VALID_DATES_PER_GLACIER,
) -> tuple[list[int], list[int]]:
    """
    Hold back the last first-year acquisition dates of each glacier for validation.

    Splitting by date keeps all tiles of an image in the same set. The latest dates are used because
    the model has to predict later images from earlier ones.

    Args:
        tiles: Tile entries ``(image_path, mask_path, top, left)`` from a ``GlacierDataset``.
        first_year_idx: Indices of the first-year tiles, from ``split_first_year``.
        valid_dates_per_glacier: Number of dates to hold back for each glacier name.

    Returns:
        ``(train, valid)``, two lists of indices into ``tiles``.
    """
    dates: dict[str, set[date]] = {}
    for i in first_year_idx:
        name, acquired = get_glacier_date(tiles[i])
        dates.setdefault(name, set()).add(acquired)

    valid_dates = {name: sorted(found, reverse=True)[: valid_dates_per_glacier[name]] for name, found in dates.items()}

    train: list[int] = []
    valid: list[int] = []
    for i in first_year_idx:
        name, acquired = get_glacier_date(tiles[i])
        if acquired in valid_dates[name]:
            valid.append(i)
        else:
            train.append(i)
    return train, valid
