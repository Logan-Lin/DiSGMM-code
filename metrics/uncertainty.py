import torch
from einops import repeat

from models.seq_model import get_batch_mask
from .likelyhood import flat_gmm, flat_categorical


class PICP:
    def __init__(self, confidence_scale=1.0, weight_thres=0.0, weighted=False, select_step=None):
        self.name = f'PICP-c{confidence_scale}-w{weight_thres}-weighted{int(weighted)}'
        self.confidence_scale = confidence_scale
        self.weight_thres = weight_thres
        self.weighted = weighted
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))
        
    def __call__(self, weight, mean, var, samples, num_samples):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)
        in_span = torch.zeros_like(samples).bool()
        for model_i in range(mean.size(-1)):
            scale = self.confidence_scale
            if self.weighted:
                scale *= weight[:, model_i]
            left = (mean[:, model_i] - scale * var[:, model_i]).unsqueeze(-1)  # (B, 1)
            right = (mean[:, model_i] + scale * var[:, model_i]).unsqueeze(-1)
            _in_span = torch.logical_and(left <= samples, samples <= right)
            _in_span = torch.logical_and(_in_span, weight[:, model_i].unsqueeze(-1) >= self.weight_thres)
            in_span = torch.logical_or(in_span, _in_span)  # (B, nsample)

        mask = get_batch_mask(samples.size(0), samples.size(-1), num_samples.long())
        metric = in_span.masked_select(~mask).float()
        return metric


class CategoricalPICP:
    def __init__(self, min_val, max_val, weight_thres=0.1, select_step=None):
        self.name = f'CatPICP-min{min_val}-max{max_val}-w{weight_thres}'
        self.min_val = min_val
        self.max_val = max_val
        self.weight_thres = weight_thres
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

    def __call__(self, categories, samples, num_samples):
        categories, samples, num_samples = flat_categorical(categories, samples, num_samples, self.select_step)
        nbins = categories.size(-1)
        label_categories = torch.floor((samples - self.min_val) / (self.max_val - self.min_val) * nbins).long()  # (B, nsamples)
        in_bin = torch.zeros_like(samples).bool()  # (B, nsamples)
        for bin_i in range(nbins):
            _in_bin = torch.logical_and(repeat(categories[:, bin_i] >= self.weight_thres, 
                                               'B -> B nsamples', nsamples=samples.size(-1)),
                                        label_categories == bin_i)  # (B, nsamples)
            in_bin = torch.logical_or(in_bin, _in_bin)

        mask = get_batch_mask(samples.size(0), samples.size(-1), num_samples.long())
        metric = in_bin.masked_select(~mask).float()
        return metric


class Interval:
    def __init__(self, select_step=None):
        self.name = f'Interval'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

    def __call__(self, weight, mean, var, samples, num_samples):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)
        metric = (var * weight).sum(-1)
        metric = metric.masked_select(num_samples > 0)
        return metric