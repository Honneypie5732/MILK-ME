import torch
import torch.nn as nn


class CNN_LSTM_MILK(nn.Module):
    def __init__(self, input_dim, conv_channels=128, lstm_hidden=128, lstm_layers=1, dropout=0.3, num_classes=5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=conv_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(conv_channels)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(conv_channels)

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(input_size=conv_channels, hidden_size=lstm_hidden, num_layers=lstm_layers, batch_first=True, bidirectional=False)
        self.classifier = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x, lengths=None):
        # x: (batch, seq_len, feat_dim)
        x = x.transpose(1, 2)  # (batch, feat_dim, seq_len)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = x.transpose(1, 2)  # (batch, seq_len, conv_channels)
        if lengths is not None:
            # lengths may be a padding mask (batch, seq_len) or a 1-D tensor of lengths
            if torch.is_tensor(lengths) and lengths.dim() == 2:
                # assume mask where valid positions are 1 (or non-zero)
                lengths_tensor = lengths.long().sum(dim=1)
            else:
                # try to convert to tensor
                lengths_tensor = torch.as_tensor(lengths)
            # ensure on CPU and 1-D
            lengths_tensor = lengths_tensor.cpu().long()
            # guard against empty or invalid lengths
            if lengths_tensor.numel() == 0:
                out, (hn, cn) = self.lstm(x)
                last = hn[-1]
            else:
                # simple packing for LSTM efficiency
                packed = nn.utils.rnn.pack_padded_sequence(x, lengths_tensor, batch_first=True, enforce_sorted=False)
                packed_out, (hn, cn) = self.lstm(packed)
                out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
                last = hn[-1]
        else:
            out, (hn, cn) = self.lstm(x)
            last = hn[-1]

        last = self.dropout(last)
        logits = self.classifier(last)
        return logits


