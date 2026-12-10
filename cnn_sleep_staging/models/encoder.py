"""Shared DeepSleepNet single-epoch feature encoder."""

import torch
from torch import nn


def same_padding(length, kernel, stride):
    output_length = (length + stride - 1) // stride
    total = max((output_length - 1) * stride + kernel - length, 0)
    return (total // 2, total - total // 2), output_length


def conv_block(length, in_channels, channels, kernel, stride=1):
    padding, output_length = same_padding(length, kernel, stride)
    return nn.Sequential(
        nn.ConstantPad1d(padding, 0.0),
        nn.Conv1d(in_channels, channels, kernel, stride=stride, bias=False),
        nn.BatchNorm1d(channels, eps=1e-5, momentum=0.001),
        nn.ReLU(),
    ), output_length


def pool_block(length, size):
    padding, output_length = same_padding(length, size, size)
    return nn.Sequential(
        nn.ConstantPad1d(padding, -float("inf")),
        nn.MaxPool1d(size, stride=size),
    ), output_length


class DeepSleepNetBranch(nn.Module):
    def __init__(self, first_kernel, first_stride, first_pool, later_kernel, final_pool):
        super().__init__()
        self.first_conv, length = conv_block(3000, 1, 64, first_kernel, first_stride)
        self.first_pool, length = pool_block(length, first_pool)
        self.dropout = nn.Dropout(0.5)
        blocks = []
        for in_channels in (64, 128, 128):
            block, length = conv_block(length, in_channels, 128, later_kernel)
            blocks.append(block)
        self.later_convs = nn.Sequential(*blocks)
        self.final_pool, length = pool_block(length, final_pool)
        self.feature_size = 128 * length

    def forward(self, x):
        x = self.dropout(self.first_pool(self.first_conv(x)))
        x = self.final_pool(self.later_convs(x))
        return x.transpose(1, 2).flatten(1)


class DeepSleepNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.small = DeepSleepNetBranch(50, 6, 8, 8, 4)
        self.large = DeepSleepNetBranch(400, 50, 4, 6, 2)
        self.feature_size = self.small.feature_size + self.large.feature_size
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(torch.cat((self.small(x), self.large(x)), dim=1))
