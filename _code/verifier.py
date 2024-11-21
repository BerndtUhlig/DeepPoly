import argparse
import torch
import torch.nn as nn
from torch import optim

from AbstractBox import *
from _code.DeepPolyNN import DeepPolyNN
from networks import get_network
from utils.loading import parse_spec
from skip_block import SkipBlock

DEVICE = "cpu"


def analyze(
    net: torch.nn.Module, inputs: torch.Tensor, eps: float, true_label: int
) -> bool:
    """
    Analyzes the given network with the given input and epsilon.
    :param net: Network to analyze.
    :param inputs: Input to analyze.
    :param eps: Epsilon to analyze.
    :param true_label: True label of the input.
    :return: True if the network is verified, False otherwise.
    """
    print(net)

    deepPolyNet = DeepPolyNN(net,eps,true_label,inputs)
    print("PARAMETERS")
    print(deepPolyNet.parameters())
    optimizer = optim.AdamW(deepPolyNet.parameters(), lr=1.5)

    for i in range(100):

        optimizer.zero_grad()
        lb, ub = deepPolyNet(inputs)
        print(f"EPOCH {i}: LOWER BOUND: {lb}, UPPER BOUND: {ub}")
        true_lb = lb[true_label]
        if true_lb > max([ub for i, ub in enumerate(ub) if i != true_label]):
            return True

        # Exclude the true interval
        mask = torch.arange(len(lb)) != true_label

        # Compute penalties for intervals whose upper bound is greater than the true lower bound

        loss = torch.clamp(ub[mask] - true_lb, min=0).sum()
        loss.backward()
        optimizer.step()

    return False

def propagate(model, box) -> AbstractBox:
    print(model)
    for layer in model:
        if isinstance(layer, nn.Flatten):
            box.lb = box.lb.flatten()
            box.ub = box.lb.flatten()
            box.init_lb = box.init_lb.flatten()
            box.init_ub = box.init_ub.flatten()
        elif isinstance(layer, nn.Conv2d):
            box = box.propagate_conv(layer)
        elif isinstance(layer, nn.Linear):
            box = box.propagate_linear(layer)
        elif isinstance(layer, nn.ReLU):
            box = box.propagate_relu(layer)
        elif isinstance(layer, nn.ReLU6):
            box = box.propagate_relu6(layer)
        elif isinstance(layer, SkipBlock):
            box = box.propagate_skip(layer)
        else:
            raise NotImplementedError(f'Unsupported layer type: {type(layer)}')
    return box


def main():
    parser = argparse.ArgumentParser(
        description="Neural network verification using DeepPoly relaxation."
    )
    parser.add_argument(
        "--net",
        type=str,
        choices=[
            "fc_linear",
            "fc_base",
            "fc_w",
            "fc_d",
            "fc_dw",
            "fc6_base",
            "fc6_w",
            "fc6_d",
            "fc6_dw",
            "conv_linear",
            "conv_base",
            "conv6_base",
            "conv_d",
            "skip",
            "skip_large",
            "skip6",
            "skip6_large",
        ],
        required=True,
        help="Neural network architecture which is supposed to be verified.",
    )
    parser.add_argument("--spec", type=str, required=True, help="Test case to verify.")
    args = parser.parse_args()

    true_label, dataset, image, eps = parse_spec(args.spec)

    # print(args.spec)

    if dataset == "mnist":
        in_ch, in_dim, num_class = 1, 28, 10
    elif dataset == "cifar10":
        in_ch, in_dim, num_class = 3, 32, 10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    net = get_network(
        args.net,
        in_ch=in_ch,
        in_dim=in_dim,
        num_class=num_class,
        weight_path=f"models/{dataset}_{args.net}.pt",
    ).to(DEVICE)

    image = image.to(DEVICE)
    out = net(image.unsqueeze(0))

    pred_label = out.max(dim=1)[1].item()
    assert pred_label == true_label

    if analyze(net, image, eps, true_label):
        print("verified")
    else:
        print("not verified")


if __name__ == "__main__":
    main()
