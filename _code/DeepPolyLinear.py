import torch
import torch.nn as nn

from _code.DeepPolyLayer import DeepPolyLayer


class DeepPolyLinear(DeepPolyLayer):

    def __init__(self, fc:nn.Linear, predecessor, init_lb, init_ub):
        super().__init__(fc,predecessor,init_lb,init_ub)
        self.original_layer = fc
        self.predecessor = predecessor
        self.original_weight = fc.weight.detach()
        self.bias_ub = fc.bias.detach() if fc.bias is not None else torch.zeros((fc.out_features, 1))
        self.bias_lb = fc.bias.detach() if fc.bias is not None else torch.zeros((fc.out_features, 1))
        if predecessor is None:
            self.weight_lb = {1: fc.weight.detach()}
            self.weight_ub = {1: fc.weight.detach()}
            self.lb = init_lb
            self.ub = init_ub
        else:
            self.weight_lb = {max(predecessor.weight_lb.keys()) + 1: fc.weight.detach()}
            self.weight_ub = {max(predecessor.weight_ub.keys()) + 1: fc.weight.detach()}
            self.lb = predecessor.lb
            self.ub = predecessor.ub



    def forward(self, bounds):
        lower_bound, upper_bound = bounds
        if self.predecessor is None:
            # Separate the positive and negative weights
            w_pos = torch.clamp(self.original_weight, min=0)  # Positive weights
            w_neg = torch.clamp(self.original_weight, max=0)  # Negative weights

            # Vectorized operations for the bounds
            res_lb = w_pos @ lower_bound + w_neg @ upper_bound
            res_ub = w_pos @ upper_bound + w_neg @ lower_bound
            res_lb += self.bias_lb
            res_ub += self.bias_ub
            self.lb = res_lb
            self.ub = res_ub

        else:
            weight_ub, bias_ub, weight_lb, bias_lb = self.backsubstitute()

            w_pos_lb = torch.clamp(weight_lb, min=0)  # Positive weights
            w_pos_ub = torch.clamp(weight_ub, min=0)  # Positive weights
            w_neg_lb = torch.clamp(weight_lb, max=0)  # Negative weights
            w_neg_ub = torch.clamp(weight_ub, max=0)  # Negative weights

            self.lb = w_pos_lb @ self.init_lb + w_neg_lb @ self.init_ub + bias_lb
            self.ub = w_pos_ub @ self.init_ub + w_neg_ub @ self.init_lb + bias_ub

            assert (self.lb > self.ub).sum() == 0

        return self.lb, self.ub