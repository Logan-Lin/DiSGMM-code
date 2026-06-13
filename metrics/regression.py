import torch
from einops import rearrange, repeat

from .likelyhood import flat_gmm


class GMMMAE:
    def __init__(self, select_step=None):
        self.name = 'GMMMAE'

        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

    def __call__(self, weight, mean, var, samples, num_samples):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)

        weighted_mean = (weight * mean).sum(-1)  # (B)
        label = samples.sum(-1) / torch.clamp(num_samples, min=1)  # (B)
        mae = torch.abs(weighted_mean - label).masked_select(num_samples > 0)
        return mae


class CategoricalMAE:
    def __init__(self, min_val, max_val, select_step=None):
        self.name = f'CatMAE-min{min_val}-max{max_val}'

        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

        self.min_val = min_val
        self.max_val = max_val
        self.metric = GMMMAE(select_step=select_step)
        
    def __call__(self, categories, samples, num_samples):
        B, T, V, nbins = categories.shape
        weight = categories
        mean = torch.linspace(self.min_val, self.max_val, nbins+1, device=categories.device)
        mean = repeat((mean[:-1] + mean[1:]) / 2, 'nbins -> B T V nbins', B=B, T=T, V=V)
        return self.metric(weight, mean, torch.zeros_like(mean), samples, num_samples)