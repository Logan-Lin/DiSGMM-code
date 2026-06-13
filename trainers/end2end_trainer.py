import math

import torch
from torch import nn
from einops import rearrange, repeat

from .trainer import *


class SlidingWindowTrainer(Trainer):
    def __init__(self, models, models_name, device, datetime_key, config_i, meta_dir, ext_params,
                 adj_indices=None, partition_index=None):
        super().__init__(f'SlidingWindowTrainer', models,
                         models_name, meta_dir, device, datetime_key, config_i, ext_params)
        self.adj_indices = adj_indices
        self.partition_index = partition_index

    def _forward(self, batch, models_i, losses_i_weight):
        samples, num_samples, hists = [item.to(self.device) for item in batch]
        masker, aggregator, predictor, density_net = [
            self.models[models_i.get(m, i)] for i, m in enumerate(['masker', 'aggregator', 'predictor', 'density_net'])]

        adj, partition = None, None
        if self.adj_indices is not None:
            adj = torch.stack([self.ext_params[i] for i in self.adj_indices], 0)
        if self.partition_index is not None:
            partition = self.ext_params[self.partition_index]

        m_samples, m_num_samples, m_hists = masker(samples, num_samples, hists)
        aggregated = aggregator(m_samples, m_num_samples, m_hists)
        predicted = predictor(aggregated, adj, partition)
        density = density_net(predicted)

        total_loss = 0.0
        if losses_i_weight is not None:
            for loss_i, loss_weight in losses_i_weight:
                loss_func = self.models[loss_i]
                total_loss += loss_weight * loss_func(*density, samples, num_samples, hists)
        return total_loss, density, [samples, num_samples]

    def _estimate(self, batch, models_i):
        _, density, label = self._forward(batch, models_i, None)

        return density, label