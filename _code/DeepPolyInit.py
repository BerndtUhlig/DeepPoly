import torch
import torch.nn as nn


class DeepPolyInit(nn.Module):

    def __init__(self,eps):
        super().__init__()
        self.eps = eps


    def forward(self, x):
        return x-self.eps, x+self.eps
