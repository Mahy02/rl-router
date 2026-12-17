# The experts: a small LSTM, with or without RevIN. Guide: Phase B (B1-B2).
# RevIN idea from github.com/ts-kim/RevIN (MIT), written here in a short version.
# Channel independent: every channel goes through the SAME LSTM as its own 1-channel series.
import torch
import torch.nn as nn


class RevIN(nn.Module):
    # normalize each window with its own mean/std, then put them back on the output
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x, mode):
        # x: [B, T, C]
        if mode == 'norm':
            self.mean = x.mean(1, keepdim=True).detach()
            self.std = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + self.eps).detach()
            return (x - self.mean) / self.std * self.weight + self.bias
        else:
            x = (x - self.bias) / (self.weight + self.eps * self.eps)
            return x * self.std + self.mean


class LSTMForecaster(nn.Module):
    def __init__(self, num_channels, seq_len, pred_len, hidden=128, layers=2,
                 dropout=0.1, use_revin=False):
        super().__init__()
        self.use_revin = use_revin
        self.pred_len = pred_len
        if use_revin:
            self.revin = RevIN(num_channels)
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, pred_len)

    def forward(self, x):
        # x: [B, seq_len, C] -> [B, pred_len, C]
        B, T, C = x.shape
        if self.use_revin:
            x = self.revin(x, 'norm')
        # channel independent: put the channels in the batch
        x = x.permute(0, 2, 1).reshape(B * C, T, 1)
        out, _ = self.lstm(x)
        y = self.head(out[:, -1])                      # [B*C, pred_len]
        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        if self.use_revin:
            y = self.revin(y, 'denorm')
        return y
