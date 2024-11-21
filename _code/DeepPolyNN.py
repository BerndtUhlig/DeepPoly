import torch
import torch.nn as nn

from _code.DeepPolyConv import DeepPolyConv
from _code.DeepPolyInit import DeepPolyInit
from _code.DeepPolyLinear import DeepPolyLinear
from _code.DeepPolyReLU import DeepPolyReLU
from _code.DeepPolyRelu6 import DeepPolyRelu6
from _code.DeepPolySkip import DeepPolySkip
from _code.skip_block import SkipBlock


class DeepPolyNN(torch.nn.Module):

    def __init__(self, network, eps, true_label, input):
        super().__init__()
        self.eps = eps
        self.init_ub = input + eps
        self.init_lb = input - eps
        layers = [DeepPolyInit(self.eps)]
        predecessor = None
        for idx, layer in enumerate(network):
            if isinstance(layer, nn.Linear):
                layers.append(DeepPolyLinear(layer, predecessor, self.init_lb, self.init_ub))
            elif isinstance(layer, nn.ReLU):
                layers.append(DeepPolyReLU(layer, predecessor, self.init_lb, self.init_ub, predecessor.out_features))
            elif isinstance(layer, nn.ReLU6):
                layers.append(DeepPolyRelu6(layer, predecessor, self.init_lb, self.init_ub, predecessor.out_features))

            elif isinstance(layer, nn.Conv2d):
                layers.append(DeepPolyConv(layer, predecessor, self.init_lb, self.init_ub))
            elif isinstance(layer, SkipBlock):
                layers.append(DeepPolySkip(layer, predecessor, self.init_lb, self.init_ub))
            else:
                raise NotImplementedError(f'Unsupported layer type: {type(layer)} in DeepPolyNN')

            predecessor = layer
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        self.net(x)
