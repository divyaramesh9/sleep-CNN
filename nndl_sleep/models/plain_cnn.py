"""DeepSleepNet CNN-only classification head and initialization."""

from torch import nn

from .encoder import DeepSleepNetEncoder


class DeepSleepNetCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.encoder = DeepSleepNetEncoder()
        self.classifier = nn.Linear(self.encoder.feature_size, n_classes)

    def first_conv_weights(self):
        return (
            self.encoder.small.first_conv[1].weight,
            self.encoder.large.first_conv[1].weight,
        )

    def forward(self, x):
        return self.classifier(self.encoder(x))


def initialize_weights(layer):
    if isinstance(layer, (nn.Conv1d, nn.Linear)):
        fan_in = layer.weight[0].numel()
        std = (2.0 / fan_in) ** 0.5
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
