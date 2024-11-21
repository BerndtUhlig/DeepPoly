import torch
import torch.nn as nn

from _code.DeepPolyLayer import DeepPolyLayer


class DeepPolyRelu6(DeepPolyLayer):


    def __init__(self, relu6:nn.ReLU6, predecessor:DeepPolyLayer, init_lb, init_ub, in_features):
        super().__init__(relu6,predecessor,init_lb,init_ub)
        self.predecessor = predecessor
        self.lb = init_lb
        self.ub = init_ub
        self.init_ub = init_ub
        self.init_lb = init_lb
        self.lb = self.init_lb
        self.ub = self.init_ub
        self.relu6 = relu6
        self.alpha1 = torch.nn.Parameter(data=torch.randn(in_features), requires_grad=True)
        self.alpha2 = torch.nn.Parameter(data=torch.randn(in_features), requires_grad=True)



    def forward(self, bounds):
        lower_bound, upper_bound = bounds
        lb = lower_bound.reshape(-1)
        ub = upper_bound.reshape(-1)

        diag_ub = torch.zeros_like(lb)
        diag_lb = torch.zeros_like(lb)
        new_bias_ub = torch.zeros_like(lb)
        new_bias_lb = torch.zeros_like(lb)

        # Case lb > 6
        diag_ub += 6 * (lb > 0)
        diag_lb += 6 * (lb > 0)

        # Slope for when lb < 0, 0 < ub < 6
        relu_slope = torch.where((ub - lb) != 0, ub / (ub - lb), torch.tensor(0.0))

        # Slope for 0 < lb < 6, ub > 6
        relu_slope_2 = torch.where((ub - lb) != 0, (6 - lb) / (ub - lb), torch.tensor(0.0))

        # Case lb < 0, 0 < ub < 6
        crossingReluub = torch.logical_and(ub > 0, ub < 6)
        crossingRelu = torch.logical_and(lb < 0, crossingReluub)


        diag_lb += crossingRelu * self.alpha1
        diag_ub += crossingRelu * relu_slope
        new_bias_ub -= crossingRelu * relu_slope * lb

        # Case 0 < lb < 6, ub > 6
        crossingRelulb = torch.logical_and(lb > 0, lb < 6)
        crossingRelu6Partial = torch.logical_and(crossingRelulb, ub > 6)

        diag_ub += crossingRelu6Partial * self.alpha2
        diag_lb += crossingRelu6Partial * relu_slope_2
        new_bias_ub += crossingRelu6Partial * 6*(1-self.alpha2)
        new_bias_lb += crossingRelu6Partial * (6-relu_slope_2 * ub)


        # Case lb < 0, ub > 6
        crossingRelu6Full = torch.logical_and(lb < 0, ub > 6)


        diag_ub += crossingRelu6Full * self.alpha2
        new_bias_ub += crossingRelu6Full + 6*(1-self.alpha2)
        diag_lb += crossingRelu6Full * self.alpha1



        new_lb = self.relu6(self.lb)
        new_ub = self.relu6(self.ub)



        # strictly negative case doesn't contribute anything
        new_weight_lb = torch.diag(diag_lb.view(-1))
        new_weight_ub = torch.diag(diag_ub.view(-1))

        self.lb = new_lb
        self.ub = new_ub
        self.weight_lb = {max(self.predecessor.weight_lb.keys()) + 1: new_weight_lb}
        self.weight_ub = {max(self.predecessor.weight_ub.keys()) + 1: new_weight_ub}
        self.bias_ub = new_bias_ub
        self.bias_lb = new_bias_lb

        assert (self.lb > self.ub).sum() == 0

        return self.lb, self.ub