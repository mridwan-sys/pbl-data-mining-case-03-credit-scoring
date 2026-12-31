"""Pengelolaan seed acak supaya eksperimen dapat diulang."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def set_all_seeds(seed: int) -> None:
    """Kunci seed untuk python, numpy, dan (bila ada) torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # opsional, hanya jika torch terpasang
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
