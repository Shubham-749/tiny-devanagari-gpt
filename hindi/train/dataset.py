"""Random-window dataset over a pre-tokenized (prepare_data.py) binary token
array, for causal language model training.
"""

import numpy as np
import torch

DTYPE = np.uint16  # must match prepare_data.py


class TokenWindowDataset:
    """Memory-maps a .bin token file and samples random fixed-length windows.

    Not a torch.utils.data.Dataset with a fixed length -- LM pretraining
    samples windows uniformly at random over an (effectively unbounded)
    stream of steps, rather than iterating a finite indexed dataset, so this
    exposes a single get_batch() method instead of __getitem__/__len__.
    """

    def __init__(self, bin_path: str, context_length: int):
        self.data = np.memmap(bin_path, dtype=DTYPE, mode="r")
        self.context_length = context_length
        if len(self.data) <= context_length:
            raise ValueError(
                f"{bin_path} has only {len(self.data)} tokens, "
                f"need > context_length ({context_length})"
            )

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Sample batch_size random windows of context_length tokens each.

        Returns (x, y), both (batch_size, context_length): y is x shifted one
        token to the right, i.e. y[:, t] is the token that should follow
        x[:, t] -- the shift the model's cross-entropy loss expects.
        """
        max_start = len(self.data) - self.context_length - 1
        starts = np.random.randint(0, max_start, size=batch_size)

        # np.stack over a Python list of memmap slices copies into a normal
        # array; astype(int64) because embedding lookups need a signed index
        # dtype, not the on-disk uint16.
        x = np.stack([self.data[s : s + self.context_length] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.context_length] for s in starts]).astype(np.int64)

        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        return x, y
