import os
import random
import numpy as np
import torch


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('Using NVIDIA CUDA GPU')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print('Using Apple Silicon GPU (MPS)')
    elif torch.xpu.is_available():
        device = torch.device('xpu')
        print('Using Intel GPU')
    else:
        device = torch.device('cpu')
        print('Using CPU')
    return device


def set_seed(seed=42):
    # Set basic random seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # For CUDA
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    if hasattr(torch.backends, 'mps'):
        torch.mps.manual_seed(seed)

    # Optional: make dataloader workers deterministic
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

    # Return the seed (useful for logging)
    return seed
