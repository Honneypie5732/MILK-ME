import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.net(x) + self.shortcut(x)


class CNNPreferenceMILK(nn.Module):
    """
    Input: x [B, T, D], mask [B, T]
    Output: logits [B, num_classes]
    """

    def __init__(
        self,
        input_dim=512,
        channels=(128, 256),
        kernel_size=5,
        dropout=0.3,
        num_classes=5,
    ):
        super().__init__()
        c1, c2 = channels
        self.block1 = ConvBlock1D(input_dim, c1, kernel_size=kernel_size, dropout=dropout)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.block2 = ConvBlock1D(c1, c2, kernel_size=kernel_size, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(c2 * 2, c2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c2, num_classes),
        )

    @staticmethod
    def _masked_avg_and_max(x, mask):
        # x: [B, C, T], mask: [B, T]
        if mask is None:
            avg_feat = x.mean(dim=-1)
            max_feat = x.max(dim=-1).values
            return avg_feat, max_feat

        mask = mask.float().unsqueeze(1)  # [B, 1, T]
        valid_len = mask.sum(dim=-1).clamp(min=1.0)
        avg_feat = (x * mask).sum(dim=-1) / valid_len

        minus_inf = torch.finfo(x.dtype).min
        masked_x = x.masked_fill(mask == 0, minus_inf)
        max_feat = masked_x.max(dim=-1).values
        max_feat = torch.where(torch.isfinite(max_feat), max_feat, torch.zeros_like(max_feat))
        return avg_feat, max_feat

    def forward(self, x, mask=None):
        # [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)
        x = self.block1(x)

        if x.shape[-1] > 1:
            x = self.pool1(x)
            if mask is not None:
                # downsample mask to match temporal pooling (nearest keeps valid locations)
                mask = nn.functional.interpolate(mask.unsqueeze(1).float(), size=x.shape[-1], mode="nearest").squeeze(1)

        x = self.block2(x)
        avg_feat, max_feat = self._masked_avg_and_max(x, mask)
        feat = torch.cat([avg_feat, max_feat], dim=-1)
        logits = self.head(feat)
        return logits
