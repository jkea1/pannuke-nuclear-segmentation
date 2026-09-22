import os
import random

import numpy as np
import torch


def seed_everything(seed=42):
    """Configure random seeds and deterministic operations.

    Call before creating the model, DataLoaders, or CUDA tensors.
    """
    # Required for deterministic execution of certain CUDA operations.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Raise an error if an operation has no deterministic implementation.
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    """Seed Python and NumPy inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed):
    """Create an independent random generator for a DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    
    return generator