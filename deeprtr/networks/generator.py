import torch
import torch.nn as nn

def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, residual=True):
        super().__init__()

        if residual and in_channels != out_channels:
            raise ValueError("residual=True requires in_channels == out_channels")

        self.residual = residual

        self.downs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, 64, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(64, 128, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(128, 256, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(256),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(256, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(512, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(512, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(512, 512, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
            ),
        ])

        self.ups = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(512, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.Dropout(0.5),
                nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(1024, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.Dropout(0.5),
                nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(1024, 512, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(512),
                nn.Dropout(0.5),
                nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(1024, 256, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(256),
                nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(512, 128, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(128),
                nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(256, 64, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(64),
                nn.ReLU(inplace=True),
            ),
        ])

        self.final = nn.ConvTranspose2d(128, out_channels, 4, 2, 1)

        self.apply(init_weights)
        if residual:
            nn.init.zeros_(self.final.weight)
            nn.init.zeros_(self.final.bias)

    def forward(self, x):
        d1 = self.downs[0](x)
        d2 = self.downs[1](d1)
        d3 = self.downs[2](d2)
        d4 = self.downs[3](d3)
        d5 = self.downs[4](d4)
        d6 = self.downs[5](d5)
        d7 = self.downs[6](d6)

        u1 = torch.cat([self.ups[0](d7), d6], dim=1)
        u2 = torch.cat([self.ups[1](u1), d5], dim=1)
        u3 = torch.cat([self.ups[2](u2), d4], dim=1)
        u4 = torch.cat([self.ups[3](u3), d3], dim=1)
        u5 = torch.cat([self.ups[4](u4), d2], dim=1)
        u6 = torch.cat([self.ups[5](u5), d1], dim=1)

        out = self.final(u6)

        if self.residual:
            return (x + out).clamp(-1.0, 1.0)
        return torch.tanh(out)
