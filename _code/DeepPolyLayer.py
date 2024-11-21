import torch
import torch.nn as nn


class DeepPolyLayer(nn.Module):


    def __init__(self, fc, predecessor, init_lb, init_ub):
        super().__init__()
        self.init_lb = init_lb
        self.init_ub = init_ub
        self.lb = None
        self.ub = None
        self.weight_lb = None
        self.weight_ub = None
        self.bias_lb = None
        self.bias_ub = None
        self.original_weight = None
        self.predecessor = predecessor



    def backsubstitute(self):
        current = self
        curr_weight_ub = current.weight_ub.copy()
        curr_weight_lb = current.weight_lb.copy()
        curr_bias_ub = current.bias_ub
        curr_bias_lb = current.bias_lb

        while current.predecessor is not None:
            predecessor = current.predecessor
            prev_weight_ub = predecessor.weight_ub
            prev_weight_lb = predecessor.weight_lb
            prev_bias_ub = predecessor.bias_ub
            prev_bias_lb = predecessor.bias_lb

            curr_deepest_ub = curr_weight_ub.pop(max(curr_weight_ub.keys()))
            curr_deepest_lb = curr_weight_lb.pop(max(curr_weight_lb.keys()))

            curr_bias_ub = torch.clamp(curr_deepest_ub, min=0.) @ prev_bias_ub + \
                           torch.clamp(curr_deepest_ub, max=0.) @ prev_bias_lb + \
                           + curr_bias_ub

            curr_bias_lb = torch.clamp(curr_deepest_lb, min=0.) @ prev_bias_lb + \
                           torch.clamp(curr_deepest_lb, max=0.) @ prev_bias_ub + \
                           + curr_bias_lb

            for layer in prev_weight_ub.keys():

                new_ub = torch.clamp(curr_deepest_ub, min=0) @ prev_weight_ub[layer] + \
                         torch.clamp(curr_deepest_ub, max=0) @ prev_weight_lb[layer]
                new_lb = torch.clamp(curr_deepest_lb, min=0) @ prev_weight_lb[layer] + \
                         torch.clamp(curr_deepest_lb, max=0) @ prev_weight_ub[layer]
                if layer in curr_weight_ub:
                    curr_weight_ub[layer] += new_ub
                else:
                    curr_weight_ub[layer] = new_ub

                if layer in curr_weight_lb:
                    curr_weight_lb[layer] += new_lb
                else:
                    curr_weight_lb[layer] = new_lb

            current = current.predecessor

        return curr_weight_ub[1], curr_bias_ub, curr_weight_lb[1], curr_bias_lb