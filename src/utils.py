import zipfile
from pathlib import Path


def load_dataset_zip(zip_file_path: Path, output_dir_path: Path) -> None:
    """
    Load and extract dataset zip.
    """
    if not zip_file_path.exists():
        raise Exception(
            f"Could not find dataset 'data.zip' at {zip_file_path}. "
            "Please make sure it is downloaded and correctly placed."
        )

    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(path=output_dir_path)
