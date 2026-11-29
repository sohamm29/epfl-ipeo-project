import os
import zipfile


def load_dataset_zip():
    if not os.path.exists("data.zip"):
        raise Exception(
            "Could not find dataset 'data.zip' under 'epfl-ipeo-project/'. "
            "Please make sure it is downloaded and correctly placed."
        )

    with zipfile.ZipFile("data.zip", "r") as zip_ref:
        zip_ref.extractall()
