import torch
import torch.nn as nn

class DiscriminatorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, D, cond, real, generated):
        pred_real = D(cond, real)
        pred_generated = D(cond, generated.detach())

        loss_real = self.mse(pred_real, torch.ones_like(pred_real))
        loss_generated = self.mse(pred_generated, torch.zeros_like(pred_generated))
        loss = 0.5 * (loss_real + loss_generated)

        stats = {
            "d_loss": loss.detach(),
            "d_real": loss_real.detach(),
            "d_gen": loss_generated.detach(),
        }

        return loss, stats

class GanLoss(nn.Module):
    def __init__(self, lambda_l1=100.0):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, D, cond, real, generated):
        pred = D(cond, generated)

        adv = self.mse(pred, torch.ones_like(pred))
        l1 = self.l1(generated, real)
        loss = adv + self.lambda_l1 * l1

        stats = {
            "g_loss": loss.detach(),
            "g_adv": adv.detach(),
            "g_l1": l1.detach(),
        }

        return loss, stats
