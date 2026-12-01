from __future__ import annotations

import os
import random

import numpy as np

RANDOM_STATE = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Fixe les graines Python, NumPy et variables d'environnement."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
