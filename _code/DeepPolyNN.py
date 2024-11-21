import torch
import torch.nn as nn

from _code.DeepPolyConv import DeepPolyConv
from _code.DeepPolyFlatten import DeepPolyFlatten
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
        self.init_lb.flatten()
        self.init_ub.flatten()
        layers = [DeepPolyInit(self.eps)]
        predecessor = None
        prevlayer = None
        polyLayer = None
        print("START DEEPPOLY NETWORK CONSTRUCTION")
        for idx, layer in enumerate(network):
            if isinstance(layer, nn.Flatten):
                print(f"LAYER NO: {idx} - FLATTEN")
                layers.append(DeepPolyFlatten())
            elif isinstance(layer, nn.Linear):
                print(f"LAYER NO: {idx} - LINEAR")
                polyLayer = DeepPolyLinear(layer, predecessor, self.init_lb, self.init_ub)
                layers.append(polyLayer)
            elif isinstance(layer, nn.ReLU):
                print(f"LAYER NO: {idx} - RELU")
                polyLayer = DeepPolyReLU(layer, predecessor, self.init_lb, self.init_ub, prevlayer.out_features)
                layers.append(polyLayer)
            elif isinstance(layer, nn.ReLU6):
                print(f"LAYER NO: {idx} - RELU6")
                polyLayer = DeepPolyRelu6(layer, predecessor, self.init_lb, self.init_ub, prevlayer.out_features)
                layers.append(polyLayer)
            elif isinstance(layer, nn.Conv2d):
                print(f"LAYER NO: {idx} - CONV")
                polyLayer = DeepPolyConv(layer, predecessor, self.init_lb, self.init_ub)
                layers.append(polyLayer)
            elif isinstance(layer, SkipBlock):
                print(f"LAYER NO: {idx} - SKIPBLOCK")
                polyLayer = DeepPolySkip(layer, predecessor, self.init_lb, self.init_ub)
                layers.append(polyLayer)
            else:
                raise NotImplementedError(f'Unsupported layer type: {type(layer)} in DeepPolyNN')
            prevlayer = layer
            predecessor = polyLayer
        print(f"LAYER CONSTRUCTION FINISHED")
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        self.net(x)
