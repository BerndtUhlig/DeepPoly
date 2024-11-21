import torch
import torch.nn as nn

from _code.DeepPolyLayer import DeepPolyLayer


class DeepPolyFlatten(nn.Module):

    def __init__(self):
        super().__init__()



    def forward(self,bounds):
        lower_bounds, upper_bounds = bounds
        return lower_bounds.flatten(), upper_bounds.flatten()