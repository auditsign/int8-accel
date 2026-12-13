"""MNIST loaders (pixels in [0, 1], no normalisation: the integer input is round(x * 127))."""
import numpy as np
import torch
from torchvision import datasets, transforms

DATA = "data"


def mnist(train):
    return datasets.MNIST(root=DATA, train=train, download=False, transform=transforms.ToTensor())


def loader(train, batch=64, shuffle=False, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(mnist(train), batch_size=batch, shuffle=shuffle,
                                       generator=g, num_workers=0)


def mnist_numpy(train):
    """Whole split as (float32 images [n,1,28,28] in [0,1], int64 labels)."""
    ds = mnist(train)
    x = ds.data.numpy().astype(np.float32)[:, None, :, :] / 255.0
    y = ds.targets.numpy().astype(np.int64)
    return x, y
