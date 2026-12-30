"""3D encoder, style-conditioned decoder and adaptive batch normalization."""

import torch
from torch import nn
from torch.nn import functional as F


class TAdaBN3D(nn.Module):
    def __init__(self, num_features, hidden_dim=64):
        super().__init__()
        self.num_features = num_features
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

        self.domain_mlp = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * num_features),
            nn.Tanh(),
        )

    def forward(self, x):
        batch_mean = x.mean(dim=[0, 2, 3, 4], keepdim=True)
        batch_var = x.var(dim=[0, 2, 3, 4], keepdim=True, unbiased=False)

        pooled = x.mean(dim=[2, 3, 4])
        domain_params = self.domain_mlp(pooled)  # [B, 2C]
        mu_theta, sigma_theta = torch.split(domain_params, self.num_features, dim=1)

        mu_theta = mu_theta.view(-1, self.num_features, 1, 1, 1)  # [B, C, 1, 1, 1]
        sigma_theta = sigma_theta.view(-1, self.num_features, 1, 1, 1)

        x_norm = (x - batch_mean) / torch.sqrt(batch_var + 1e-5)
        x_adapted = sigma_theta * x_norm + mu_theta
        # The original BatchNorm path uses the checkpoint running stats.
        # Adaptive term starts exactly at zero, with trainable affine as before.
        baseline = F.batch_norm(
            x, self.running_mean, self.running_var, self.gamma, self.beta, False, 0.0, 1e-5
        )
        return baseline + self.gamma[None, :, None, None, None] * x_adapted


class ConvBlock(nn.Module):
    """
    Two 3D convolution layers with batch norm and leaky relu.
    Dropout is used between the two convolution layers.

    :param in_channels: (int) Input channel number.
    :param out_channels: (int) Output channel number.
    :param dropout_p: (int) Dropout probability.
    """

    def __init__(self, in_channels, out_channels, dropout_p):
        super().__init__()
        self.conv_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            TAdaBN3D(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(dropout_p),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            TAdaBN3D(out_channels),
            nn.LeakyReLU(),
        )

    def forward(self, x):
        return self.conv_conv(x)


class DownBlock(nn.Module):
    """
    3D downsampling followed by ConvBlock

    :param in_channels: (int) Input channel number.
    :param out_channels: (int) Output channel number.
    :param dropout_p: (int) Dropout probability.
    """

    def __init__(self, in_channels, out_channels, dropout_p):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(2), ConvBlock(in_channels, out_channels, dropout_p)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels1, in_channels2, out_channels, dropout_p, trilinear=True):
        super().__init__()
        self.trilinear = trilinear
        self.fc_gamma = nn.Linear(128, out_channels)
        self.fc_beta = nn.Linear(128, out_channels)
        self.relu = nn.ReLU()
        if trilinear:
            self.conv1x1 = nn.Conv3d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose3d(in_channels1, in_channels2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels2 * 2, out_channels, dropout_p)

    def forward(self, x1, x2, style):
        if self.trilinear:
            x1 = self.conv1x1(x1)
        # Torch 2.0 CUDA trilinear interpolation needs FP32.
        x1 = self.up(x1.float())

        diffZ = x2.size()[2] - x1.size()[2]
        diffY = x2.size()[3] - x1.size()[3]
        diffX = x2.size()[4] - x1.size()[4]
        x1 = F.pad(
            x1,
            [
                diffX // 2,
                diffX - diffX // 2,
                diffY // 2,
                diffY - diffY // 2,
                diffZ // 2,
                diffZ - diffZ // 2,
            ],
        )

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        gamma = self.fc_gamma(style).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        beta = self.fc_beta(style).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        out = gamma * x + beta
        return x + (
            self.relu(out + x) - self.relu(x)
        )  # preserve negative LeakyReLU activations at init


class Encoder(nn.Module):
    def __init__(self, in_chns, n_classes, ft_chns, dropout_p):
        super().__init__()
        self.in_chns = in_chns
        self.ft_chns = ft_chns
        self.n_class = n_classes
        self.dropout = dropout_p
        self.down_path = nn.ModuleList()
        self.style = StyleEncoder(in_chns)
        self.down_path.append(ConvBlock(self.in_chns, self.ft_chns[0], self.dropout[0]))
        self.down_path.append(DownBlock(self.ft_chns[0], self.ft_chns[1], self.dropout[0]))
        self.down_path.append(DownBlock(self.ft_chns[1], self.ft_chns[2], self.dropout[0]))
        self.down_path.append(DownBlock(self.ft_chns[2], self.ft_chns[3], self.dropout[0]))
        if len(self.ft_chns) == 5:
            self.down_path.append(DownBlock(self.ft_chns[3], self.ft_chns[4], self.dropout[0]))

    def forward(self, x):
        blocks = []
        style = self.style(x)
        for i, down in enumerate(self.down_path):
            x = down(x)
            if i != len(self.down_path) - 1:
                blocks.append(x)
        return blocks, x, style


class Decoder(nn.Module):
    def __init__(self, in_chns, n_classes, ft_chns, dropout_p, trilinear):
        super().__init__()
        self.in_chns = in_chns
        self.ft_chns = ft_chns
        self.n_class = n_classes
        self.dropout = dropout_p
        self.trilinear = trilinear
        self.up_path = nn.ModuleList()
        if len(self.ft_chns) == 5:
            self.up_path.append(
                UpBlock(
                    self.ft_chns[4],
                    self.ft_chns[3],
                    self.ft_chns[3],
                    dropout_p=self.dropout[1],
                    trilinear=self.trilinear,
                )
            )
        self.up_path.append(
            UpBlock(
                self.ft_chns[3],
                self.ft_chns[2],
                self.ft_chns[2],
                dropout_p=self.dropout[0],
                trilinear=self.trilinear,
            )
        )
        self.up_path.append(
            UpBlock(
                self.ft_chns[2],
                self.ft_chns[1],
                self.ft_chns[1],
                dropout_p=self.dropout[0],
                trilinear=self.trilinear,
            )
        )
        self.up_path.append(
            UpBlock(
                self.ft_chns[1],
                self.ft_chns[0],
                self.ft_chns[0],
                dropout_p=self.dropout[0],
                trilinear=self.trilinear,
            )
        )
        self.last = nn.Conv3d(self.ft_chns[0], self.n_class, kernel_size=1)

    def forward(self, x, blocks, style):
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1], style)
        return self.last(x)


class StyleEncoder(nn.Module):
    def __init__(self, in_channels=1, style_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(
                in_channels, 32, kernel_size=3, stride=2, padding=1
            ),  # [B, 32, D/2, H/2, W/2]
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 64, D/4, H/4, W/4]
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),  # [B, 128, D/8, H/8, W/8]
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),  # [B, 128, 1, 1, 1]
        )
        self.fc = nn.Linear(128, style_dim)

    def forward(self, x):
        x = self.encoder(x)  # [B, 128, 1, 1, 1]
        x = x.view(x.size(0), -1)
        style_token = self.fc(x)
        return style_token
