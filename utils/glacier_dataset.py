import torch
import torchvision.transforms as T
from torch.utils.data import Dataset

from utils.config import CONFIG, GlacierDatasetConfig

mean = torch.tensor([0.504, 0.504, 0.503])
std = torch.tensor([0.019, 0.018, 0.018])

normalize = T.Normalize(mean, std)
std_inv = 1 / (std + 1e-7)
unnormalize = T.Normalize(-mean * std_inv, std_inv)


class GlacierDataset(Dataset):
    # mean and standard deviation of input B/W images
    mean = torch.tensor([0.504, 0.504, 0.503])
    std = torch.tensor([0.019, 0.018, 0.018])

    def __init__(
        self,
        data_root: str,
        config: GlacierDatasetConfig = CONFIG.glacier_dataset,
        transforms: T.Compose | None = None,
        split: str = "train",
    ):
        """
        Instatiates internal variables to reference and organize naming and calling.
        """
        self._config = config
        self._data = []

        if transforms is not None:
            self._transforms = transforms
        else:
            T.Compose([T.Resize((self._config.tile_size, self._config.tile_size)), T.ToTensor(), normalize])

    def _compute_normalisation(self) -> None:
        """
        Given dataset, compute
        """

    def __len__(self):
        """
        Returns length of the dataset which is the length of the internal data.
        """
        return len(self._data)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Function to load an item from dataset.
        """

        ...
