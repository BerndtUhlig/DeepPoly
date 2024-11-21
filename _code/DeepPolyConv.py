import torch
import torch.nn as nn

from _code.DeepPolyLayer import DeepPolyLayer


class DeepPolyConv(DeepPolyLayer):


    def __init__(self, conv: nn.Conv2d, predecessor, init_lb, init_ub ):
        super().__init__(conv, predecessor,init_lb,init_ub)
        self.original_weight = conv.weight.detach()
        self.conv = conv
        self.lb = init_lb
        self.ub = init_ub
        self.bias_ub = conv.bias.detach()
        self.bias_lb = conv.bias.detach()
        self.predecessor = predecessor
        if self.predecessor is not None:
            self.weight_lb = {{max(self.predecessor.weight_lb.keys())+1: torch.zeros_like(self.predecessor.weight_lb)}}
            self.weight_ub = {{max(self.predecessor.weight_ub.keys())+1: torch.zeros_like(self.predecessor.weight_ub)}}





    def forward(self, lower_bound, upper_bound):
        w, output_shape = self.convmtx2(
            self.original_weight,
            lower_bound.shape,
            stride=self.conv.stride[0],
            padding=self.conv.padding[0]
        )

        out_channels, out_height, out_width = output_shape
        if self.weight_ub is None:
            w_pos = torch.clamp(w, min=0)
            w_neg = torch.clamp(w, max=0)
            res_ub = w_pos @ upper_bound.reshape(-1) + w_neg @ lower_bound.reshape(-1)
            res_lb = w_pos @ lower_bound.reshape(-1) + w_neg @ upper_bound.reshape(-1)

            if self.bias_ub is not None:
                bias = self.bias_ub.view(-1, 1).repeat(1, out_height * out_width).flatten()
                res_lb += bias
                res_ub += bias
            else:
                bias = torch.zeros_like(res_lb)
            self.bias_ub = bias
            self.bias_lb = bias
            self.weight_lb = {1:w}
            self.weight_ub = {1:w}
            self.lb = res_lb.reshape(output_shape)
            self.ub = res_ub.reshape(output_shape)
            return self.lb, self.ub
        else:
            weight_ub, bias_ub, weight_lb, bias_lb = self.backsubstitute()

            w_pos_lb = torch.clamp(weight_lb, min=0)  # Positive weights
            w_pos_ub = torch.clamp(weight_ub, min=0)  # Positive weights
            w_neg_lb = torch.clamp(weight_lb, max=0)  # Negative weights
            w_neg_ub = torch.clamp(weight_ub, max=0)  # Negative weights

            self.lb = w_pos_lb @ self.init_lb + w_neg_lb @ self.init_ub + bias_lb
            self.ub = w_pos_ub @ self.init_ub + w_neg_ub @ self.init_lb + bias_ub
            self.lb = self.lb.reshape(output_shape)
            self.ub = self.ub.reshape(output_shape)

            assert (self.lb > self.ub).sum() == 0

            return self.lb,self.ub

    def convmtx2(kernel, input_shape, stride=1, padding=0):
        in_channels, in_height, in_width = input_shape
        out_channels, _, kernel_h, kernel_w = kernel.shape

        # Calculate output dimensions
        out_height = ((in_height + 2 * padding - kernel_h) // stride) + 1
        out_width = ((in_width + 2 * padding - kernel_w) // stride) + 1

        # Initialize the convolution matrix
        conv_matrix = torch.zeros((
            out_channels * out_height * out_width,
            in_channels * in_height * in_width
        ))

        # For each output position
        for oc in range(out_channels):
            for i in range(out_height):
                for j in range(out_width):
                    # Calculate output index
                    out_idx = (oc * out_height * out_width) + (i * out_width + j)

                    # Calculate input window position
                    start_i = i * stride - padding
                    start_j = j * stride - padding

                    # For each input channel and kernel position
                    for ic in range(in_channels):
                        for ki in range(kernel_h):
                            in_i = start_i + ki
                            if not (0 <= in_i < in_height):
                                continue

                            for kj in range(kernel_w):
                                in_j = start_j + kj
                                if not (0 <= in_j < in_width):
                                    continue

                                # Calculate input index
                                in_idx = (ic * in_height * in_width) + (in_i * in_width + in_j)
                                conv_matrix[out_idx, in_idx] = kernel[oc, ic, ki, kj]

        output_shape = (out_channels, out_height, out_width)
        return conv_matrix, output_shape