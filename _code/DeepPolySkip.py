import torch
import torch.nn as nn

from _code.DeepPolyConv import DeepPolyConv
from _code.DeepPolyLayer import DeepPolyLayer
from _code.DeepPolyLinear import DeepPolyLinear
from _code.DeepPolyReLU import DeepPolyReLU
from _code.DeepPolyRelu6 import DeepPolyRelu6


class DeepPolySkip(DeepPolyLayer):

    def __init__(self, skip, predecessor, init_lb, init_ub):
        super().__init__(skip, predecessor, init_lb, init_ub)
        self.predecessor = predecessor
        self.init_ub = init_ub
        self.init_lb = init_lb
        layers = []
        for idx, layer in enumerate(skip.path):
            if isinstance(layer, nn.Linear):
                layers.append(DeepPolyLinear(layer, predecessor, self.init_lb, self.init_ub))
            elif isinstance(layer, nn.ReLU):
                layers.append(DeepPolyReLU(layer, predecessor, self.init_lb, self.init_ub, predecessor.out_features))
            elif isinstance(layer, nn.ReLU6):
                layers.append(DeepPolyRelu6(layer, predecessor, self.init_lb, self.init_ub, predecessor.out_features))
            elif isinstance(layer, nn.Conv2d):
                layers.append(DeepPolyConv(layer, predecessor, self.init_lb, self.init_ub))
            else:
                raise NotImplementedError(f'Unsupported layer type: {type(layer)} in DeepPolySkip')
            predecessor = layer
        self.path = layers

    def forward(self, bounds):
        lower_bound, upper_bound = bounds
        init_lb = lower_bound
        init_ub = upper_bound
        curr_lb = lower_bound
        curr_ub = upper_bound
        for layer in self.path:
            curr_lb, curr_ub = layer(curr_lb,curr_ub)

        return curr_lb+init_lb, curr_ub+init_ub


