import os
from abc import abstractmethod
from time import time
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm, trange
import pandas as pd

from utils import create_if_noexists, gather_all_param, get_datetime_key


class Trainer:
    def __init__(self, trainer_name, models, models_name, meta_dir, device, datetime_key, config_i, ext_params):
        self.models = [model.to(device) for model in models]

        self.device = device
        self.name = trainer_name
        self.meta_dir = meta_dir
        self.device = device
        self.datetime_key = datetime_key
        self.config_i = config_i

        self.log_dir = os.path.join(self.meta_dir, 'log')
        create_if_noexists(self.log_dir)
        self.model_dir = os.path.join(self.meta_dir, 'models', trainer_name, models_name)
        self.pred_dir = os.path.join(self.meta_dir, 'predictions')
        create_if_noexists(self.pred_dir)

        self.ext_params = [param.to(device) for param in ext_params]

    @abstractmethod
    def _forward(self, batch):
        pass

    @abstractmethod
    def _estimate(self, batch):
        pass

    @abstractmethod
    def _get_meta_iterator(meta, batch_size, prop):
        pass

    def train(self, train_iter, num_epoch, lr, models_i={}, losses_i_weight=None):
        optimizer = torch.optim.Adam(gather_all_param(*self.models), lr=lr)
        for model in self.models:
            model.train()

        train_logs = []
        desc = 'Training, avg loss %.5f'
        with trange(num_epoch, desc=desc % 0.0) as bar:
            for epoch in bar:
                loss_log = []
                s_time = time()
                for batch in tqdm(train_iter, desc='-->Traversing', leave=False):
                    optimizer.zero_grad()
                    loss, *_ = self._forward(batch, models_i, losses_i_weight)
                    loss.backward()
                    optimizer.step()
                    loss_log.append(loss.item())
                e_time = time()
                avg_loss = np.mean(loss_log)
                bar.set_description(desc % avg_loss)
                train_logs.append([epoch, e_time-s_time, avg_loss])

        train_logs = pd.DataFrame(train_logs, columns=['epoch', 'time', 'loss'])
        train_logs.to_hdf(os.path.join(self.log_dir, f'{self.datetime_key}.h5'), key='train_log')

    @torch.no_grad()
    def eval(self, eval_iter, evalset_name, density_metrics, models_i={}, save_pred=False):
        for model in self.models:
            model.eval()

        pred_densities = []
        metric_results = defaultdict(list)
        eval_times = []
        for batch in tqdm(eval_iter, desc='Evaluating'):
            s_time = time()
            pred_density, label = self._estimate(batch, models_i)
            e_time = time()
            eval_times.append(e_time - s_time)

            pred_densities.append(pred_density)
            for metric in density_metrics:
                metric_result = metric(*pred_density, *label)
                metric_results[metric.name].append(metric_result)
        for metric_name, metric_result in metric_results.items():
            metric_results[metric_name] = torch.cat(metric_result, 0).mean().item()
        metric_results['time'] = np.sum(eval_times)
        eval_log = pd.Series(metric_results)

        print(eval_log)
        eval_log.to_hdf(os.path.join(self.log_dir, f'{self.datetime_key}.h5'), 
                        key=f'c{self.config_i}_eval_metrics_{get_datetime_key()}')

        if save_pred:
            pred_densities = [torch.cat(d, 0).cpu().numpy() for d in zip(*pred_densities)]
            np.savez(os.path.join(self.pred_dir, f'{self.datetime_key}_e{self.config_i}_pred.npz'), *pred_densities)

        return eval_log.iloc[0]

    def save_models(self, trainset_name):
        create_if_noexists(os.path.join(self.model_dir, trainset_name))
        for model in self.models:
            torch.save(model.state_dict(), os.path.join(self.model_dir, trainset_name, f'{model.name}.model'))

    def load_models(self, trainset_name):
        for model in self.models:
            model.load_state_dict(torch.load(os.path.join(self.model_dir, trainset_name, f'{model.name}.model'),
                                             map_location=self.device))
