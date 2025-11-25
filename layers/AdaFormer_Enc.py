import torch
import torch.nn as nn
import torch.nn.functional as F

class Filter(nn.Module):

    def __init__(self, d_model, Dropout=0.1):
        super(Filter, self).__init__()
        self.d_model = d_model
        self.band_width = 96
        self.scale = 0.02
        self.sparsity_threshold = 0.01
        self.dropout = Dropout

        self.w = nn.Parameter(self.scale * torch.randn(2, self.d_model))
        self.w1 = nn.Parameter(self.scale * torch.randn(2, self.d_model))

        self.rb1 = nn.Parameter(self.scale * torch.randn(self.d_model))
        self.ib1 = nn.Parameter(self.scale * torch.randn(self.d_model))

        self.rb2 = nn.Parameter(self.scale * torch.randn(self.d_model))
        self.ib2 = nn.Parameter(self.scale * torch.randn(self.d_model))

        self.layernorm1 = nn.LayerNorm(self.d_model)
        self.layernorm2 = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(self.dropout)

        self.fc = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model)
        )

    def global_filter(self, x):
        B, N, _ = x.shape
        o1_real = torch.zeros([B, N // 2 + 1, self.d_model],
                              device=x.device)
        o1_imag = torch.zeros([B, N // 2 + 1, self.d_model],
                              device=x.device)

        o2_real = torch.zeros([B, N // 2 + 1, self.d_model],
                              device=x.device)
        o2_imag = torch.zeros([B, N // 2 + 1, self.d_model],
                              device=x.device)

        o1_real = F.relu(
            torch.einsum('bid,d->bid', x.real, self.w[0]) - \
            torch.einsum('bid,d->bid', x.imag, self.w[1]) + \
            self.rb1
        )

        o1_imag = F.relu(
            torch.einsum('bid,d->bid', x.imag, self.w[0]) + \
            torch.einsum('bid,d->bid', x.real, self.w[1]) + \
            self.ib1
        )

        o2_real = (
                torch.einsum('bid,d->bid', o1_real, self.w1[0]) - \
                torch.einsum('bid,d->bid', o1_imag, self.w1[1]) + \
                self.rb2
        )

        o2_imag = (
                torch.einsum('bid,d->bid', o1_imag, self.w1[0]) + \
                torch.einsum('bid,d->bid', o1_real, self.w1[1]) + \
                self.ib2
        )

        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        y = torch.view_as_complex(y)
        return y

    def forward(self, x):

        B, N, L = x.shape
        x = self.layernorm1(x)
        x = torch.fft.rfft(x, dim=1, norm='ortho')
        weight = self.global_filter(x)
        x = x * weight
        x = torch.fft.irfft(x, n=N, dim=1, norm="ortho")
        x = self.layernorm2(x)
        x = self.dropout(x)
        x = self.fc(x)

        # B, N, L = x.shape
        # x_in = x
        # x = torch.fft.rfft(x, dim=1, norm='ortho')
        # weight = self.global_filter(x)
        # x = x * weight
        # x = torch.fft.irfft(x, n=N, dim=1, norm="ortho")
        # x = self.layernorm1(x + x_in)
        # #x = self.dropout(x)
        # x_in = x
        # x = self.fc(x)
        # x = self.layernorm2(x + x_in)

        return x



class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=2,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.filter = Filter(d_model)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.w = nn.Parameter(torch.ones(2))
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, x_input, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(
            x_input, x_input, x_input,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )

        x = x_input + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        x1 = self.norm2(x + y)
        x2 = self.filter(x_input)

        w1 = torch.exp(self.w[0]) / torch.sum(torch.exp(self.w))
        w2 = torch.exp(self.w[1]) / torch.sum(torch.exp(self.w))

        x = w1 * x1 + w2 * x2

        y = x
        x = self.fc(x)
        x = y + x

        return self.norm3(x), attn
        #return self.norm3(x), [(w1, w2)]


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x [B, L, D]
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)

        return x, attns