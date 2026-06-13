import math

import torch
from torch import nn
import torch.nn.init as init
from einops import rearrange, repeat
from torch_scatter import scatter_mean

from .layers import LearnableFourierFeatures, TemporalConvNet


class SpatialBlock(nn.Module):
    def __init__(self, ks, c_in, c_out):
        super(SpatialBlock, self).__init__()
        self.theta = nn.Parameter(torch.FloatTensor(c_in, c_out, ks))
        self.b = nn.Parameter(torch.FloatTensor(1, c_out, 1, 1))
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.theta, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(self.theta)
        bound = 1 / math.sqrt(fan_in)
        init.uniform_(self.b, -bound, bound)

    def forward(self, x, Lk):
        # x: [b, c_in, time, n_nodes]
        # Lk: [3, n_nodes, n_nodes]
        if len(Lk.shape) == 2: # if supports_len == 1:
            Lk=Lk.unsqueeze(0)
        x_c = torch.einsum("knm,bitm->bitkn", Lk, x)
        x_gc = torch.einsum("iok,bitkn->botn", self.theta,
                            x_c) + self.b  # [b, c_out, time, n_nodes]
        return torch.relu(x_gc + x)


class Chomp(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size
    def forward(self, x):
        return x[:, :, :, : -self.chomp_size]


class TcnBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation_size=1, droupout=0.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation_size = dilation_size
        self.padding = (self.kernel_size - 1) * self.dilation_size

        self.conv = nn.Conv2d(c_in, c_out, kernel_size=(1, self.kernel_size), padding=(0, self.padding), dilation=(1, self.dilation_size))

        self.chomp = Chomp(self.padding)
        self.drop =  nn.Dropout(droupout)

        self.net = nn.Sequential(self.conv, self.chomp, self.drop)

        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) if c_in != c_out else None


    def forward(self, x):
        # x: (B, C_in, V, T) -> (B, C_out, V, T)
        out = self.net(x)
        x_skip = x if self.shortcut is None else self.shortcut(x)

        return out + x_skip


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, d_h, n_supports, V, kernel_size=3):
        """
        :param c_in: in channels
        :param c_out: out channels
        :param kernel_size:
        TCN convolution
            input: (B, c_in, V, T)
            output:(B, c_out, V, T)
        """
        super().__init__()
        self.tcn1 = TcnBlock(c_in, c_out, kernel_size=kernel_size)
        self.tcn2 = TcnBlock(c_out, c_out, kernel_size=kernel_size)
        self.shortcut = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, (1,1))
        self.t_conv = nn.Conv2d(d_h, c_out, (1,1))
        self.spatial = SpatialBlock(n_supports, c_out, c_out)
        self.norm = nn.LayerNorm([V, c_out])

    def forward(self, x, A_hat):
        # x: (B, c_in, V, T), return (B, c_out, V, T)

        h = self.tcn1(x)

        h = self.tcn2(h)

        h = self.norm(h.transpose(1,3)).transpose(1,3) # (B, c_out, V, T)

        h = h.transpose(2,3) #(B, c_out, V, T)
        h = self.spatial(h, A_hat).transpose(2,3) # (B, c_out, V, T)
        return h + self.shortcut(x)


class DownBlock(nn.Module):
    def __init__(self, c_in, c_out, d_h, n_supports, V):
        """
        :param c_in: in channels, out channels
        :param c_out:
        """
        super().__init__()
        self.res = ResidualBlock(c_in, c_out, d_h, n_supports, V, kernel_size=3)

    def forward(self, x, supports):
        # x: (B, c_in, V, T), return (B, c_out, V, T)

        return self.res(x, supports)


class Downsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_in,  kernel_size= (1,3), stride=(1,2), padding=(0,1))

    def forward(self, x: torch.Tensor, supports):
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, c_in, c_out, d_h, n_supports, V):
        super().__init__()
        self.res = ResidualBlock(c_in + c_out, c_out, d_h, n_supports, V, kernel_size=3)

    def forward(self, x, supports):
        return self.res(x, supports)


class DualResUpBlock(nn.Module):
    def __init__(self, c_in, c_out, d_h, n_supports, V):
        super().__init__()
        self.res = ResidualBlock(c_in + c_out*2, c_out, d_h, n_supports, V, kernel_size=3)

    def forward(self, x, supports):
        return self.res(x, supports)


class Upsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.ConvTranspose2d(c_in, c_in, (1, 4), (1, 2), (0, 1))

    def forward(self, x, supports):
        return  self.conv(x)


class MiddleBlock(nn.Module):
    def __init__(self, c_in, d_h, n_supports, V):
        super().__init__()
        self.res1 = ResidualBlock(c_in, c_in, d_h, n_supports, V, kernel_size=3)
        self.res2 = ResidualBlock(c_in, c_in, d_h, n_supports, V, kernel_size=3)

    def forward(self, x, supports):
        x = self.res1(x, supports)
        x = self.res2(x, supports)

        return x


class SpatialAggBlock(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
    
    def forward(self, x, partition):
        B, F, V, T = x.shape
        C = partition.max().long().item() + 1
        x = rearrange(x, 'B F V T -> (B T V) F')
        partition = repeat(partition, 'V -> B V', B=B*T) + (torch.arange(B*T, device=x.device) * C).unsqueeze(-1)
        partition = rearrange(partition, 'B V -> (B V)')
        agg = scatter_mean(x, index=partition.long(), dim=0)
        agg = rearrange(agg, '(B T C) E -> B E C T', C=C, B=B)
        return agg


class SpatialExpBlock(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.node_encode = LearnableFourierFeatures(1, num_channels)

    def forward(self, x, partition):
        B, F, C, T = x.shape
        x = rearrange(x, 'B F C T -> (B T C) F')
        partition = repeat(partition, 'V -> B V', B=B*T) + (torch.arange(B*T, device=x.device) * C).unsqueeze(-1)
        partition = rearrange(partition, 'B V -> (B V)')
        x = torch.index_select(x, 0, partition.long())
        x = rearrange(x, '(B T V) F -> B F V T', B=B, T=T)
        enc = self.node_encode(repeat(torch.arange(x.size(2), device=x.device).float(), 'V -> 1 V 1'))  # (1, V, F)
        enc = repeat(enc, '1 V F -> B F V T', B=B, T=T)
        return x + enc


class UGnetPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, channel_multipliers, n_supports, V, n_modules, node_embed_size):
        """_summary_

        Args:
            d_h (int): size of hidden features
            T (int): number of temporal steps
            F (int): size of input and output features
            channel_multipliers (list): l
            n_supports (int): number of adjacency matrics
            n_modules (int): number of Conv modules in each downsample and upsample blocks.
        """
        super().__init__()
        self.name = f'UGnetPredictor-h{hidden_size}-m{n_modules}-c{",".join(map(str, channel_multipliers))}'

        # number of resolutions
        n_resolutions = len(channel_multipliers)

        # first half of U-Net = decreasing resolution
        down = []
        # number of channels
        out_channels = in_channels = hidden_size
        for i in range(n_resolutions):
            out_channels = in_channels * channel_multipliers[i]
            for _ in range(n_modules):
                down.append(DownBlock(in_channels, out_channels, hidden_size, n_supports, V))
                in_channels = out_channels

            # down sample at all resolution except the last
            if i < n_resolutions - 1:
                down.append(Downsample(in_channels))

        self.down = nn.ModuleList(down)

        self.middle = MiddleBlock(out_channels, hidden_size, n_supports, V)

        # #### Second half of U-Net - increasing resolution
        up = []
        in_channels = out_channels
        for i in reversed(range(n_resolutions)):
            out_channels = in_channels
            for _ in range(n_modules):
                up.append(UpBlock(in_channels, out_channels, hidden_size, n_supports, V))

            out_channels = in_channels // channel_multipliers[i]
            up.append(UpBlock(in_channels, out_channels, hidden_size, n_supports, V))
            in_channels = out_channels
            # up sample at all resolution except last
            if i > 0:
                up.append(Upsample(in_channels))

        self.up = nn.ModuleList(up)

        self.node_embed = nn.Embedding(V, node_embed_size)
        self.x_proj = nn.Conv2d(input_size+node_embed_size, hidden_size, (1,1))
        self.out_conv = nn.Conv2d(hidden_size, input_size, (1,1))

    def forward(self, x: torch.Tensor, adj, partition):
        """_summary_

        Args:
            x (torch.Tensor): input graph features, with shape (B, T, V, F)
            t (torch.Tensor): _description_
            adj (torch.Tensor): adjacency matrix with shape (n_supports, N, N).

        Returns:
            _type_: _description_
        """
        node_embed = self.node_embed(torch.arange(x.size(2)).long().to(x.device))
        x = torch.cat([x, repeat(node_embed, 'V E -> B T V E', B=x.size(0), T=x.size(1))], -1)
        x = self.x_proj(rearrange(x, 'B T V F -> B F V T'))

        temp_h = [x]
        for temp_module in self.down:
            x = temp_module(x, adj)
            temp_h.append(x)
        x = self.middle(x, adj)
        for temp_module in self.up:
            if isinstance(temp_module,  Upsample):
                x = temp_module(x, adj)
            else:
                x = torch.cat((x, temp_h.pop()), dim=1)
                x = temp_module(x, adj)

        e = self.out_conv(x)
        e = rearrange(e, 'B F V T -> B T V F')
        return e


class STUnetPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, channel_multipliers, n_supports, V, n_modules, node_embed_size, output_size=None) -> None:
        """_summary_

        Args:
            d_h (int): size of hidden features
            T (int): number of temporal steps
            F (int): size of input and output features
            channel_multipliers (list): l
            n_supports (int): number of adjacency matrics
            n_modules (int): number of Conv modules in each downsample and upsample blocks.
        """
        super().__init__()
        self.name = f'STUnetPredictor-h{hidden_size}-m{n_modules}-c{",".join(map(str, channel_multipliers))}'
        if node_embed_size == 0:
            self.name += '-nonode'

        # number of resolutions
        n_resolutions = len(channel_multipliers)

        # first half of U-Net = decreasing resolution
        down = []
        # number of channels
        out_channels = in_channels = hidden_size
        spa_agg = [SpatialAggBlock(in_channels)]
        for i in range(n_resolutions):
            out_channels = in_channels * channel_multipliers[i]
            for _ in range(n_modules):
                down.append(DownBlock(in_channels, out_channels, hidden_size, n_supports, V))
                spa_agg.append(SpatialAggBlock(out_channels))
                in_channels = out_channels

            # down sample at all resolution except the last
            if i < n_resolutions - 1:
                down.append(Downsample(in_channels))
                spa_agg.append(SpatialAggBlock(in_channels))

        self.down = nn.ModuleList(down)
        self.spa_agg = nn.ModuleList(spa_agg)

        self.middle = MiddleBlock(out_channels, hidden_size, n_supports, V)

        # #### Second half of U-Net - increasing resolution
        up = []
        in_channels = out_channels
        spa_exp = []
        for i in reversed(range(n_resolutions)):
            out_channels = in_channels
            for _ in range(n_modules):
                up.append(DualResUpBlock(in_channels, out_channels, hidden_size, n_supports, V))
                spa_exp.append(SpatialExpBlock(out_channels))

            out_channels = in_channels // channel_multipliers[i]
            up.append(DualResUpBlock(in_channels, out_channels, hidden_size, n_supports, V))
            spa_exp.append(SpatialExpBlock(out_channels))
            in_channels = out_channels
            # up sample at all resolution except last
            if i > 0:
                up.append(Upsample(in_channels))
                spa_exp.append(nn.Module())

        self.up = nn.ModuleList(up)
        self.spa_exp = nn.ModuleList(spa_exp)

        self.node_embed = nn.Embedding(V, node_embed_size)
        self.x_proj = nn.Conv2d(input_size+node_embed_size, hidden_size, (1,1))
        self.out_conv = nn.Conv2d(hidden_size, input_size if output_size is None else output_size, (1,1))
        self.node_embed_size = node_embed_size

    def forward(self, x: torch.Tensor, adj, partition):
        """_summary_

        Args:
            x (torch.Tensor): input graph features, with shape (B, T, V, F)
            t (torch.Tensor): _description_
            adj (torch.Tensor): adjacency matrix with shape (n_supports, N, N).

        Returns:
            _type_: _description_
        """
        if self.node_embed_size > 0:
            node_embed = self.node_embed(torch.arange(x.size(2)).long().to(x.device))
            x = torch.cat([x, repeat(node_embed, 'V E -> B T V E', B=x.size(0), T=x.size(1))], -1)
        x = self.x_proj(rearrange(x, 'B T V F -> B F V T'))

        temp_h = [x]
        spa_h = [self.spa_agg[0](x, partition)]
        for temp_module, spa_module in zip(self.down, self.spa_agg[1:]):
            x = temp_module(x, adj)
            temp_h.append(x)
            spa_h.append(spa_module(x, partition))
        x = self.middle(x, adj)
        for temp_module, spa_module in zip(self.up, self.spa_exp):
            if isinstance(temp_module,  Upsample):
                x = temp_module(x, adj)
            else:
                spa_x = spa_module(spa_h.pop(), partition)
                x = torch.cat((x, temp_h.pop(), spa_x), dim=1)
                x = temp_module(x, adj)

        e = self.out_conv(x)
        e = rearrange(e, 'B F V T -> B T V F')
        return e


class GCWCPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, n_supports, V, C):
        super().__init__()
        self.name = f'GCWCPredictor-h{hidden_size}'

        self.input_block = nn.Sequential(nn.Linear(input_size, hidden_size), nn.LeakyReLU())
        self.spatial_block = SpatialBlock(n_supports, hidden_size, hidden_size)
        self.agg_block = SpatialAggBlock(hidden_size)
        self.expand_block = nn.Linear(C * hidden_size, V * hidden_size)

    def forward(self, x, adj, partition):
        B, T, V, F = x.shape
        x = rearrange(x, 'B T V F -> (B T V) F')
        h = self.input_block(x)
        h = rearrange(h, '(B T V) F -> B F T V', B=B, T=T)
        h = self.spatial_block(h, adj)
        h = rearrange(h, 'B F T V -> B F V T')
        h = self.agg_block(h, partition)  # (B F C T)

        h = rearrange(h, 'B F C T -> (B T) (C F)')
        h = rearrange(self.expand_block(h), '(B T) (V F) -> B T V F', B=B, T=T, V=V)
        return h


class SSTGCNPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, n_supports):
        super().__init__()
        self.name = f'SSTGCNPredictor-h{hidden_size}'

        self.input_mlp = nn.Sequential(nn.Linear(input_size, hidden_size), nn.LeakyReLU())
        self.tcn = TcnBlock(hidden_size, hidden_size, kernel_size=3)
        self.gcn = SpatialBlock(n_supports, hidden_size, hidden_size)
    
    def forward(self, x, adj, *param):
        B, T, V, F = x.shape
        x = rearrange(x, 'B T V F -> (B T V) F')
        h = self.input_mlp(x)
        h = rearrange(h, '(B T V) F -> B F V T', B=B, T=T)

        h = self.tcn(h)
        h = rearrange(h, 'B F V T -> B F T V')
        h = self.gcn(h, adj)
        h = rearrange(h, 'B F T V -> B T V F')
        return h


class ConGCPredictor(nn.Module):
    def __init__(self, input_size, num_channels, output_size, node_embed_size, n_supports, V, C):
        super().__init__()
        self.name = f'ConGCPredictor-c{",".join(map(str, num_channels))}'

        self.tcn = TemporalConvNet(num_inputs=input_size, num_channels=num_channels)
        self.node_embed = nn.Embedding(V, node_embed_size)
        self.gcn = GCWCPredictor(num_channels[-1] + node_embed_size, output_size, n_supports, V, C)

    def forward(self, x, adj, partition):
        B, T, V, F = x.shape
        x = rearrange(x, 'B T V F -> (B V) T F')

        hidden = rearrange(self.tcn(rearrange(x, 'B T C -> B C T')), '(B V) F T -> B T V F', B=B)
        node_embed = self.node_embed(torch.arange(V).long().to(x.device))
        hidden = torch.cat([hidden, repeat(node_embed, 'V E -> B T V E', B=B, T=T)], -1)
        hidden = self.gcn(hidden, adj, partition)
        return hidden