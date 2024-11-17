import torch
import torch.nn as nn


class AbstractBox:
    def __init__(
            self,
            init_lb: torch.Tensor,
            init_ub: torch.Tensor,
            lb: torch.Tensor = None,
            ub: torch.Tensor = None,
            weight_lb: torch.Tensor = None,
            weight_ub: torch.Tensor = None,
            bias_lb: torch.Tensor = None,
            bias_ub: torch.Tensor = None,
            predecessor: 'AbstractBox' = None
    ):
        if lb is not None and ub is not None:
            assert lb.shape == ub.shape
            assert (lb > ub).sum() == 0
        self.lb = lb
        self.ub = ub
        self.init_lb = init_lb
        self.init_ub = init_ub
        self.weight_lb = weight_lb
        self.weight_ub = weight_ub
        self.bias_lb = bias_lb
        self.bias_ub = bias_ub
        self.predecessor = predecessor

    @staticmethod
    def construct_initial_box(x: torch.Tensor, eps: float) -> 'AbstractBox':
        init_lb = torch.clamp(x - eps, 0., 1.)
        init_ub = torch.clamp(x + eps, 0., 1.)

        return AbstractBox(
            lb=init_lb,
            ub=init_ub,
            init_lb=init_lb,
            init_ub=init_ub,
            weight_lb=None,
            weight_ub=None,
            bias_lb=None,
            bias_ub=None
        )

    def backsubstitute(self):
        current = self
        curr_weight_ub = current.weight_ub
        curr_weight_lb = current.weight_lb
        curr_bias_ub = current.bias_ub
        curr_bias_lb = current.bias_lb

        while current.predecessor is not None:
            predecessor = current.predecessor
            prev_weight_ub = predecessor.weight_ub
            prev_weight_lb = predecessor.weight_lb
            prev_bias_ub = predecessor.bias_ub
            prev_bias_lb = predecessor.bias_lb

            curr_bias_ub = torch.clamp(curr_weight_ub, min=0.) @ prev_bias_ub + \
                           torch.clamp(curr_weight_ub, max=0.) @ prev_bias_lb + \
                            + curr_bias_ub

            curr_bias_lb = torch.clamp(curr_weight_lb, min=0.) @ prev_bias_lb + \
                           torch.clamp(curr_weight_lb, max=0.) @ prev_bias_ub + \
                            + curr_bias_lb

            curr_weight_ub = torch.clamp(curr_weight_ub, min=0) @ prev_weight_ub + \
                             torch.clamp(curr_weight_ub, max=0) @ prev_weight_lb



            curr_weight_lb = torch.clamp(curr_weight_lb, min=0) @ prev_weight_lb + \
                             torch.clamp(curr_weight_lb, max=0) @ prev_weight_ub



            current = current.predecessor


        return curr_weight_ub, curr_bias_ub, curr_weight_lb, curr_bias_lb

    def propagate_linear(self, fc: nn.Linear) -> 'AbstractBox':
        if self.weight_ub is None:
            # Separate the positive and negative weights
            w_pos = torch.clamp(fc.weight, min=0)  # Positive weights
            w_neg = torch.clamp(fc.weight, max=0)  # Negative weights

            # Vectorized operations for the bounds
            res_lb = w_pos @ self.lb + w_neg @ self.ub
            res_ub = w_pos @ self.ub + w_neg @ self.lb

            if fc.bias is not None:
                res_lb += fc.bias
                res_ub += fc.bias

            return AbstractBox(
                lb=res_lb,
                ub=res_ub,
                init_lb=self.init_lb,
                init_ub=self.init_ub,
                weight_lb=fc.weight,
                weight_ub=fc.weight,
                bias_lb=fc.bias if fc.bias is not None else torch.zeros((fc.out_features, 1)),
                bias_ub=fc.bias if fc.bias is not None else torch.zeros((fc.out_features, 1)),
                predecessor=None
            )
        else:
            res = AbstractBox(
                self.init_lb,
                self.init_ub,
                lb=None,
                ub=None,
                weight_lb=fc.weight,
                weight_ub=fc.weight,
                bias_lb=fc.bias if fc.bias is not None else torch.zeros((fc.out_features, 1)),
                bias_ub=fc.bias if fc.bias is not None else torch.zeros((fc.out_features, 1)),
                predecessor=self
            )

            weight_ub, bias_ub, weight_lb, bias_lb = res.backsubstitute()

            w_pos_lb = torch.clamp(weight_lb, min=0)  # Positive weights
            w_pos_ub = torch.clamp(weight_ub, min=0)  # Positive weights
            w_neg_lb = torch.clamp(weight_lb, max=0)  # Negative weights
            w_neg_ub = torch.clamp(weight_ub, max=0)  # Negative weights

            res.lb = torch.matmul(w_pos_lb, res.init_lb) + torch.matmul(w_neg_lb, res.init_ub) + bias_lb
            res.ub = torch.matmul(w_pos_ub, res.init_ub) + torch.matmul(w_neg_ub, res.init_lb) + bias_ub

            assert (res.lb > res.ub).sum() == 0

            return res

    def propagate_relu6(self, relu6: nn.ReLU6) -> 'AbstractBox':
        diag_ub = torch.zeros_like(self.lb)
        diag_lb = torch.zeros_like(self.lb)
        new_bias_ub = torch.zeros_like(self.lb)
        new_bias_lb = torch.zeros_like(self.lb)

        # Slope for when lb < 0, 0 < ub < 6
        relu_slope = torch.where((self.ub - self.lb) != 0, self.ub / (self.ub - self.lb), torch.tensor(0.0))

        # Slope for 0 < lb < 6, ub > 6
        relu6_slope_1 = torch.where((self.ub - self.lb) != 0, (6-self.lb)/(self.ub - self.lb), torch.tensor(0.0))

        # First Slope for lb < 0, ub > 6
        relu6_slope_2a = torch.where((self.ub - self.lb) != 0, (6/(6-self.lb)), torch.tensor(0.0))

        # Second Slope for lb < 0, ub > 6
        relu6_slope_2b = torch.where((self.ub - self.lb) != 0, (6/self.ub), torch.tensor(0.0))

        # Case lb > 6
        diag_ub += 6*(self.lb > 0)
        diag_lb += 6*(self.lb > 0)


        # Case lb < 0, 0 < ub < 6
        crossingReluub = torch.logical_and(self.ub>0, self.ub < 6)
        crossingRelu = torch.logical_and(self.lb<0, crossingReluub)

        # ub <= -lb
        diag_ub += crossingRelu * (self.ub <= -self.lb) * relu_slope
        new_bias_ub -= crossingRelu * (self.ub <= -self.lb) * relu_slope * self.lb

        # ub > -lb
        diag_lb += crossingRelu * (self.ub > -self.lb) * torch.ones_like(self.lb)
        diag_ub += crossingRelu * (self.ub > -self.lb) * relu_slope
        new_bias_ub -= crossingRelu * (self.ub > - self.lb) * relu_slope * self.lb

        # Case 0 < lb < 6, ub > 6
        crossingRelulb =  torch.logical_and(self.lb > 0, self.lb < 6)
        crossingRelu6Partial = torch.logical_and(crossingRelulb, self.ub > 6)


        # 6-lb <= ub - 6
        diag_lb += crossingRelu6Partial * (6-self.lb <= self.ub - 6) * relu6_slope_1
        new_bias_lb += crossingRelu6Partial * (6-self.lb <= self.ub - 6) * (6 - relu6_slope_1 * self.ub)
        diag_ub += crossingRelu6Partial * (6-self.lb <= self.ub - 6) * 6

        # 6-lb > ub - 6
        diag_lb += crossingRelu6Partial * (6-self.lb > self.ub - 6) * relu6_slope_1
        new_bias_lb += crossingRelu6Partial * (6-self.lb > self.ub - 6) * (6 - relu6_slope_1 * self.ub)
        diag_ub += crossingRelu6Partial * (6-self.lb > self.ub - 6) * torch.ones_like(self.lb)

        # Case lb < 0, ub > 6
        crossingRelu6Full = torch.logical_and(self.lb < 0, self.ub > 6)

        #diag_ub += crossingRelu6Full * 6

        diag_ub += crossingRelu6Full * relu6_slope_2a
        new_bias_ub += crossingRelu6Full * 6 * (1 - relu6_slope_2a)
        diag_lb += crossingRelu6Full * relu6_slope_2b

        # ub <= 6-lb
        #diag_ub += crossingRelu6Full * (self.ub <= 6-self.lb) * relu6_slope_2a
        #new_bias_ub +=  crossingRelu6Full * (self.ub <= 6-self.lb) * 6 * (1 - relu6_slope_2a)

        # ub > 6-lb
        #diag_ub += crossingRelu6Full * (self.ub > 6-self.lb) * 6
        #diag_lb += crossingRelu6Full * (self.ub > 6-self.lb) * relu6_slope_2b

        new_lb = relu6(self.lb)
        new_ub = relu6(self.ub)

        # strictly negative case doesn't contribute anything
        new_weight_lb = torch.diag(diag_lb.view(-1))
        new_weight_ub = torch.diag(diag_ub.view(-1))

        assert (new_lb > new_ub).sum() == 0

        return AbstractBox(
            lb=new_lb,
            ub=new_ub,
            init_lb=self.init_lb,
            init_ub=self.init_ub,
            weight_lb=new_weight_lb,
            weight_ub=new_weight_ub,
            bias_lb=new_bias_lb,
            bias_ub=new_bias_ub,
            predecessor=self
        )

    def propagate_relu(self, relu: nn.ReLU) -> 'AbstractBox':
        diag_ub = torch.zeros_like(self.lb)
        diag_lb = torch.zeros_like(self.lb)
        new_bias_ub = torch.zeros_like(self.lb)

        slope = torch.where((self.ub - self.lb) != 0, self.ub / (self.ub - self.lb), torch.tensor(0.0))

        # Case l > 0:
        diag_ub += (self.lb > 0)
        diag_lb += (self.lb > 0)

        # Case l < 0 && u > 0
        crossing = torch.logical_and(self.lb < 0, self.ub > 0)

        # u <= -l
        diag_ub += crossing * (self.ub <= -self.lb) * slope
        new_bias_ub -= crossing * (self.ub <= -self.lb) * slope * self.lb

        # u > -l
        diag_lb += crossing * (self.ub > -self.lb) * torch.ones_like(self.lb)
        diag_ub += crossing * (self.ub > -self.lb) * slope
        new_bias_ub -= crossing * (self.ub > - self.lb) * slope * self.lb

        # strictly negative case doesn't contribute anything
        new_weight_lb = torch.diag(diag_lb.view(-1))
        new_weight_ub = torch.diag(diag_ub.view(-1))

        new_lb = relu(self.lb)
        new_ub = relu(self.ub)

        assert (new_lb > new_ub).sum() == 0

        return AbstractBox(
            lb=new_lb,
            ub=new_ub,
            init_lb=self.init_lb,
            init_ub=self.init_ub,
            weight_lb=new_weight_lb,
            weight_ub=new_weight_ub,
            bias_lb=torch.zeros_like(new_bias_ub),
            bias_ub=new_bias_ub,
            predecessor=self
        )
