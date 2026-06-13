from math import sqrt

import torch
from scipy.stats import norm
from tqdm import tqdm
from einops import rearrange, repeat

from .likelyhood import flat_gmm


class CRPS:
    def __init__(self, select_step=None):
        self.name = 'CRPS'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))
        
    def __call__(self, weight, mean, var, samples, num_samples):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)

        results = []
        for alpha, mu, sigma, sample, num_sample in tqdm(zip(weight, mean, var, samples, num_samples), 
                                                         total=weight.size(0), desc='Calculating CRPS', leave=False):
            for i in range(int(num_sample.item())):
                results.append(self._crps_mixnorm(sample[i].cpu(), mu.cpu(), sigma.cpu(), alpha.cpu()).item())
        return torch.tensor(results, device=weight.device)

    @staticmethod
    def _crps_mixnorm(x, mus, sigmas, alphas):
        M = len(mus)
    
        def A(mu1, mu2, sig1, sig2):
            sig = sqrt(sig1**2 + sig2**2)
            sx = (mu1-mu2)/sig
            return sx * sig * (2*norm.cdf(sx) - 1) + 2*sig*norm.pdf(sx)

        total = 0
        for i in range(M):
            total += alphas[i] * A(x,mus[i], 0,sigmas[i])
    
        for i in range(M):
            for j in range(M):
                total -= 0.5 * alphas[i] * alphas[j] * A(mus[i],mus[j], sigmas[i],sigmas[j])
        return total


class CategoricalCRPS:
    def __init__(self, min_val, max_val, var_scale=2, select_step=None):
        super().__init__()
        self.name = f'CatCRPS-sc{var_scale}'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

        self.min_val = min_val
        self.max_val = max_val
        self.var_scale = var_scale
        self.crps = CRPS(select_step=select_step)

    def __call__(self, categories, samples, num_samples):
        B, T, V, nbins = categories.shape
        weight = categories
        mean = torch.linspace(self.min_val, self.max_val, nbins+1, device=categories.device)
        mean = repeat((mean[:-1] + mean[1:]) / 2, 'nbins -> B T V nbins', B=B, T=T, V=V)
        var = (self.max_val - self.min_val) / nbins / self.var_scale
        var = repeat(torch.tensor([var], device=categories.device), '1 -> B T V nbins', B=B, T=T, V=V, nbins=nbins)

        return self.crps(weight, mean, var, samples, num_samples)