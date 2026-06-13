from einops import repeat
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
import numpy as np

from .layers import *


class FFNGuassianMixtureModel(nn.Module):
    def __init__(self, input_size, hidden_size, n_model):
        super().__init__()
        self.name = f'FFNGMM-h{hidden_size}-n{n_model}'

        self.weight_ffn = nn.Sequential(MLP(input_size, hidden_size, n_model), nn.Softmax(-1))
        self.mean_ffn = nn.Sequential(MLP(input_size, hidden_size, n_model), nn.Softplus())
        self.logvar_ffn = MLP(input_size, hidden_size, n_model)

    def forward(self, x):
        weight = self.weight_ffn(x)
        mean = self.mean_ffn(x)
        var = torch.exp(self.logvar_ffn(x))

        return weight, mean, var


class FFNCategorical(nn.Module):
    def __init__(self, input_size, hidden_size, n_bins):
        super().__init__()
        self.name = f'FFNCat-h{hidden_size}-n{n_bins}'
    
        self.ffn = nn.Sequential(MLP(input_size, hidden_size, n_bins), nn.Softmax(-1))
    
    def forward(self, x):
        categories = self.ffn(x)

        return categories,


class HistAggregator(nn.Module):
    def __init__(self, min_num_samples=0):
        super().__init__()
        self.name = f'HistAgg-min{min_num_samples}'

        self.min_num_samples = min_num_samples

    def forward(self, samples, num_samples, hists):
        hists = hists.masked_fill((num_samples < self.min_num_samples).unsqueeze(-1), 0)
        return hists


class HACategorical(nn.Module):
    def __init__(self, min_val, max_val, n_bins):
        super().__init__()
        self.name = f'HACat-n{n_bins}'
        self.min_val = min_val
        self.max_val = max_val
        self.n_bins = n_bins

    def fit(self, historical_samples):
        self.hist_models = []
        for samples in tqdm(historical_samples, desc='-->Fitting', leave=False):
            hist_model = torch.histogram(samples.cpu(), bins=self.n_bins, range=(self.min_val, self.max_val))[0] / samples.size(0)
            self.hist_models.append(hist_model)
        self.hist_models = torch.stack(self.hist_models, 0)  # (V, n_bins)

    def forward(self, samples, num_samples, hists):
        B, T, V, N = samples.shape
        density = repeat(self.hist_models, 'V N -> B T V N', B=B, T=T).to(samples.device)
        return density,


class HAGaussianMixtureModel(nn.Module):
    def __init__(self, n_model):
        super().__init__()
        self.name = f'HAGMM-n{n_model}'
        self.n_model = n_model
    
    def fit(self, historical_samples):
        self.weights, self.means, self.vars = [], [], []
        for samples in tqdm(historical_samples, desc='-->Fitting', leave=False):
            gmm_model = GaussianMixture(n_components=self.n_model)
            gmm_model.fit(samples.unsqueeze(-1).detach().cpu().numpy())
            self.weights.append(gmm_model.weights_)
            self.means.append(gmm_model.means_)
            self.vars.append(gmm_model.covariances_)
        self.weights = torch.from_numpy(np.stack(self.weights, 0))  # (V, N)
        self.means = torch.from_numpy(np.stack(self.means, 0)).squeeze(-1)
        self.vars = torch.from_numpy(np.stack(self.vars, 0)).squeeze(-1).squeeze(-1)

    def forward(self, samples, num_samples, hists):
        B, T, V, N = samples.shape
        weights = repeat(self.weights, 'V N -> B T V N', B=B, T=T).to(samples.device)
        means = repeat(self.means, 'V N -> B T V N', B=B, T=T).to(samples.device)
        vars = repeat(self.vars, 'V N -> B T V N', B=B, T=T).to(samples.device)
        return weights, means, vars