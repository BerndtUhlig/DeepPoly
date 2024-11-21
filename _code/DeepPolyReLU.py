import torch
import torch.nn as nn

from _code.DeepPolyLayer import DeepPolyLayer


class DeepPolyReLU(DeepPolyLayer):

    def __init__(self, relu: nn.ReLU, predecessor, init_lb, init_ub, in_features):
        super().__init__(relu,predecessor,init_lb,init_ub)

        self.init_ub = init_ub
        self.init_lb = init_lb
        self.lb = self.init_lb
        self.ub = self.init_ub
        self.weight_ub = {}
        self.weight_lb = {max(self.predecessor.weight_lb) +1 : torch.zeros(1)}
        self.weight_ub = {max(self.predecessor.weight_ub) + 1: torch.zeros(1)}
        self.relu = relu
        self.alpha = torch.nn.Parameter(data=torch.randn(in_features), requires_grad=True)



    def forward(self, bounds):
        lower_bound, upper_bound = bounds
        lb = lower_bound.reshape(-1)
        ub = upper_bound.reshape(-1)

        diag_ub = torch.zeros_like(ub)
        diag_lb = torch.zeros_like(lb)

        new_bias_ub = torch.zeros_like(lower_bound)

        slope = torch.where((ub - lb) != 0, ub / (ub - lb), torch.tensor(0.0))

        #Case l > 0
        diag_ub += (lb > 0)
        diag_lb += (lb > 0)

        crossing = torch.logical_and(lb < 0, ub > 0)

        # Upper Bound
        diag_ub += crossing*slope
        new_bias_ub -= crossing*slope*lb

        # Lower Bound
        diag_lb += crossing*self.alpha



        # strictly negative case doesn't contribute anything
        new_weight_lb = torch.diag(diag_lb.view(-1))
        new_weight_ub = torch.diag(diag_ub.view(-1))

        new_lb = self.relu(self.lb)
        new_ub = self.relu(self.ub)

        assert (new_lb > new_ub).sum() == 0

        self.weight_lb = {max(self.predecessor.weight_lb.keys())+1: new_weight_lb}
        self.weight_ub = {max(self.predecessor.weight_ub.keys()) + 1: new_weight_ub}
        self.bias_lb = torch.zeros_like(new_bias_ub)
        self.bias_ub = new_bias_ub

        return new_lb, new_ub






