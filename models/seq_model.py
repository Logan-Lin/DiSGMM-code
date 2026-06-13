from einops import repeat, rearrange
from torch.nn.utils.rnn import pack_padded_sequence

from .layers import *


def get_batch_mask(B, L, valid_len):
    mask = repeat(torch.arange(end=L, device=valid_len.device),
                  'L -> B L', B=B) >= repeat(valid_len, 'B -> B L', L=L)  # (B, L)
    return mask


class RNNAggregator(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, concat):
        super().__init__()
        self.name = f'RNN-i{input_size}-h{hidden_size}-l{num_layers}-cat{concat}'
        self.concat = concat

        self.sample_encode = LearnableFourierFeatures(1, input_size, 10)
        self.num_encode = LearnableFourierFeatures(1, hidden_size, 10)

        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.start_token = nn.Parameter(torch.randn(input_size), requires_grad=True)

    def forward(self, samples, num_samples, hists):
        B, T, V, N = samples.shape
        samples = rearrange(samples, 'B T V N -> (B T V) N')
        num_samples = rearrange(num_samples, 'B T V -> (B T V)')

        encoded = self.sample_encode(samples.unsqueeze(-1))  # (B, N, E)
        encoded = torch.cat([repeat(self.start_token, 'E -> B 1 E', B=B*T*V), encoded], 1)
        packed_seq = pack_padded_sequence(encoded, lengths=num_samples.long().cpu()+1, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed_seq)
        hidden = hidden[0]

        num_sample_encoded = self.num_encode(num_samples.unsqueeze(-1))
        if self.concat:
            hidden = torch.cat([hidden, num_sample_encoded], -1)  # (B, 2*E)
        else:
            hidden = hidden + num_sample_encoded  # (B, E)

        hidden = rearrange(hidden, '(B T V) E -> B T V E', B=B, T=T)
        return hidden


class TransformerAggregator(nn.Module):
    """
    Sample aggregator based on Transformer encoder.
    """

    def __init__(self, d_model, nhead, hidden_size, num_layers, concat):
        super().__init__()
        self.name = f'TransAgg-d{d_model}-n{nhead}-h{hidden_size}-l{num_layers}-cat{concat}'
        self.concat = concat

        self.sample_encode = LearnableFourierFeatures(1, d_model, 10)
        self.num_encode = LearnableFourierFeatures(1, d_model, 10)

        trans_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                 dim_feedforward=hidden_size, batch_first=True)
        self.transformer = nn.TransformerEncoder(trans_layer, num_layers=num_layers)

    def forward(self, samples, num_samples, hists):
        """
        :param samples: a mini-batch of samples. Shape: (batch, num_samples).
        :param num_samples: number of valid samples in the input batch. Shape: (batch).
        """
        B, T, V, N = samples.shape
        samples = rearrange(samples, 'B T V N -> (B T V) N')
        num_samples = rearrange(num_samples, 'B T V -> (B T V)')

        encoded = self.sample_encode(samples.unsqueeze(-1))  # (B, N, E)
        aggregated = self.transformer(encoded)  # (B, 1+N, E)
        aggregated = aggregated.masked_fill(get_batch_mask(B*T*V, N, num_samples).unsqueeze(-1), 0)
        aggregated = aggregated.sum(1) / torch.clamp(num_samples, min=1).unsqueeze(-1)

        num_sample_encoded = self.num_encode(num_samples.unsqueeze(-1))
        # if self.concat:
            # aggregated = torch.cat([aggregated, num_sample_encoded], -1)  # (B, 2*E)
        if not self.concat:
            aggregated = aggregated + num_sample_encoded  # (B, E)

        aggregated = rearrange(aggregated, '(B T V) E -> B T V E', B=B, T=T)
        return aggregated


class TCNAggregator(nn.Module):
    def __init__(self, input_size, num_channels):
        super().__init__()
        self.name = f'TCNAgg-i{input_size}-c{",".join(map(str, num_channels))}'

        self.sample_encode = LearnableFourierFeatures(1, input_size, 10)
        self.tcn = TemporalConvNet(num_inputs=input_size, num_channels=num_channels)

    def forward(self, samples, num_samples, hists):
        B, T, V, N = samples.shape
        samples = rearrange(samples, 'B T V N -> (B T V) N')
        num_samples = rearrange(num_samples, 'B T V -> (B T V)')

        encoded = self.sample_encode(samples.unsqueeze(-1))  # (B, N, E)
        aggregated = rearrange(self.tcn(rearrange(encoded, 'B N C -> B C N')), 'B C N -> B N C')
        aggregated = aggregated.masked_fill(get_batch_mask(B*T*V, N, num_samples).unsqueeze(-1), 0)
        aggregated = aggregated.sum(1) / torch.clamp(num_samples, min=1).unsqueeze(-1)

        aggregated = rearrange(aggregated, '(B T V) E -> B T V E', B=B, T=T)
        return aggregated


class TCNPredictor(nn.Module):
    def __init__(self, input_size, num_channels):
        super().__init__()
        self.name = f'TCNPre-i{input_size}-c{",".join(map(str, num_channels))}'

        self.tcn = TemporalConvNet(num_inputs=input_size, num_channels=num_channels)

    def forward(self, x, *params):
        B, T, V, E = x.shape

        h = rearrange(self.tcn(rearrange(x, 'B T V E -> (B V) E T')), '(B V) E T -> B T V E', B=B)
        return h
