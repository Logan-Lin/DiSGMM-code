import os
import json
from argparse import ArgumentParser
from multiprocessing import freeze_support

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from data import Data
import dataloader
import utils
import trainers
import models
import losses
import metrics


if __name__ == '__main__':
    # Parse command line arguments
    parser = ArgumentParser()
    parser.add_argument('-c', '--config', help='name of the config file to use', type=str, required=True)
    parser.add_argument('--cuda', help='index of the cuda device to use', type=int)
    args = parser.parse_args()

    # Assign cuda device
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)
    os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
    device = f'cuda:0' if torch.cuda.is_available() and args.cuda is not None else 'cpu'
    # freeze_support()

    # Assign exclusive datetime key
    datetime_key = utils.get_datetime_key()
    print(f'Datetime key: {datetime_key}')

    # Load config file
    with open(f'configs/{args.config}.json', 'r') as fp:
        config_list = json.load(fp)

    for config_i, config in enumerate(config_list):
        # Load dataset.
        dataset_entry = config['dataset']
        data = Data(**dataset_entry)
        # Save config file related to a datetime key.
        config_cache_dir = os.path.join(data.cache_dir, 'config')
        utils.create_if_noexists(config_cache_dir)
        with open(os.path.join(config_cache_dir, f'{datetime_key}.json'), 'w') as fp:
            json.dump(config_list, fp)

        num_repeat = dataset_entry.get('repeat', 1)
        best_metric = 0.0
        for entry_i in range(num_repeat):
            print(f'\n===={entry_i+1}/{num_repeat} repeat====')
            # Initialize all models, including loss function.
            model_list = []
            for model_entry in config['models']:
                model_name = model_entry['name']
                model_config = model_entry.get('config', {})

                if model_name == 'UGnetPredictor':
                    model = models.gnn_model.UGnetPredictor(**model_config, V=data.num_roads)
                elif model_name == 'STUnetPredictor':
                    model = models.gnn_model.STUnetPredictor(**model_config, V=data.num_roads)
                elif model_name == 'TCNPredictor':
                    model = models.seq_model.TCNPredictor(**model_config)
                elif model_name == 'GCWCPredictor':
                    model = models.gnn_model.GCWCPredictor(**model_config, V=data.num_roads)
                elif model_name == 'SSTGCNPredictor':
                    model = models.gnn_model.SSTGCNPredictor(**model_config)
                elif model_name == 'ConGCPredictor':
                    model = models.gnn_model.ConGCPredictor(**model_config, V=data.num_roads)

                elif model_name == 'PortionMasker':
                    model = models.mask_model.PortionMasker(**model_config)

                elif model_name == 'FFNGaussianMixtureModel':
                    model = models.ffn_model.FFNGuassianMixtureModel(**model_config)
                elif model_name == 'FFNCategorical':
                    model = models.ffn_model.FFNCategorical(n_bins=dataset_entry['nbins'], **model_config)
                elif model_name == 'HACategorical':
                    model = models.ffn_model.HACategorical(min_val=data.min_v, max_val=data.max_v, n_bins=dataset_entry['nbins'])
                elif model_name == 'HAGaussianMixtureModel':
                    model = models.ffn_model.HAGaussianMixtureModel(**model_config)

                elif model_name == 'RNNAggregator':
                    model = models.seq_model.RNNAggregator(**model_config)
                elif model_name == 'TransformerAggregator':
                    model = models.seq_model.TransformerAggregator(**model_config)
                elif model_name == 'TCNAggregator':
                    model = models.seq_model.TCNAggregator(**model_config)
                elif model_name == 'HistAggregator':
                    model = models.ffn_model.HistAggregator(**model_config)

                elif model_name == 'MDNLoss':
                    model = losses.mle_loss.MDNLoss(**model_config)
                elif model_name == 'SampledMDNLoss':
                    model = losses.mle_loss.SampledMDNLoss(**model_config)
                elif model_name == 'CategoricalKLLoss':
                    model = losses.kl_loss.CategoricalKLLoss(**model_config)
                elif model_name == 'GMMNormalizeLoss':
                    model = losses.norm_loss.GMMNormalizeLoss(**model_config)
                else:
                    raise NotImplementedError(model_name)
                print(model.name, round(utils.cal_model_size(model), 5), 'MB')

                model_list.append(model)
            models_name = '+'.join([model.name for model in model_list])

            # Load extra parameters.
            ext_params = []
            if 'ext_params' in config:
                for param_entry in config['ext_params']:
                    param_name = param_entry['name']
                    param_config = param_entry.get('config', {})
                    if param_name == 'edge':
                        param = data.get_edges(**param_config)
                    elif param_name == 'adj':
                        param = utils.asym_adj(data.get_adj(**param_config))
                    elif param_name == 'trans_adj':
                        param = utils.asym_adj(data.get_adj(**param_config).T)
                    elif param_name == 'partition':
                        param = data.load_roadnet_partition(**param_config)
                    else:
                        raise NotImplementedError(param_name)
                    param = torch.from_numpy(param).float()
                    ext_params.append(param)

            # Build trainer.
            trainer_entry = config['trainer']
            trainer_name = trainer_entry['name']
            trainer_config = trainer_entry.get('config', {}) | {'models': model_list, 'models_name': models_name, 'device': device,
                                                                'datetime_key': datetime_key, 'config_i': config_i, 'meta_dir': data.cache_dir,
                                                                'ext_params': ext_params}
            if trainer_name == 'SlidingWindowTrainer':
                trainer = trainers.end2end_trainer.SlidingWindowTrainer(**trainer_config)
            elif trainer_name == 'HistoricalAvgTrainer':
                trainer = trainers.ha_trainer.HistoricalAvgTrainer(V=data.num_roads, **trainer_config)
            else:
                raise NotImplementedError(trainer_name)

            # Prepare dataloader for the training and evaluation sets.
            dataloader_entry = trainer_entry['dataloader']
            dataloader_name = dataloader_entry['name']
            if dataloader_name == 'SlidingWindow':
                LoaderClass = dataloader.SlidingWindowDataset
            else:
                raise NotImplementedError(dataloader_name)
            
            trainset_config = dataloader_entry.get('trainset_config', {})
            evalset_config = dataloader_entry.get('evalset_config', {})
            train_loader = LoaderClass(*data.load_samples(dataset_entry['span_length'], 0), 
                                       data.load_hists(dataset_entry['span_length'], dataset_entry['nbins'], 0),
                                       **trainset_config)
            train_iter = DataLoader(train_loader, batch_size=dataset_entry['batch_size'], shuffle=True, num_workers=4, 
                                    collate_fn=LoaderClass.collate_fn)
            his_samples, his_num_samples= data.load_samples(dataset_entry['span_length'], dataset_entry['evalset_i']-1)
            his_hists = data.load_hists(dataset_entry['span_length'], dataset_entry['nbins'], dataset_entry['evalset_i']-1)
            eval_loader = LoaderClass(*data.load_samples(dataset_entry['span_length'], dataset_entry['evalset_i']), 
                                      data.load_hists(dataset_entry['span_length'], dataset_entry['nbins'], dataset_entry['evalset_i']),
                                      **evalset_config, 
                                      his_samples=his_samples, his_num_samples=his_num_samples, his_hists=his_hists)
            eval_iter = DataLoader(eval_loader, batch_size=dataset_entry['batch_size'], shuffle=False, num_workers=4, 
                                    collate_fn=LoaderClass.collate_fn)
            print('Train loader:', train_loader.name)

            # Train models.
            load_models = trainer_entry.get('load', False)
            if load_models:
                trainer.load_models(train_loader.name)
            else:
                train_param = trainer_entry.get('train_param', {})
                train_meta = data.load_samples(dataset_entry['span_length'], 0)
                trainer.train(train_iter, **train_param)

            # Evaluate the estimated density.
            density_metrics = []
            for metric_entry in trainer_entry['eval_metrics']:
                metric_name = metric_entry['name']
                metric_param = metric_entry.get('config', {})

                if metric_name == 'MDN':
                    metric = metrics.likelyhood.MDN(**metric_param)
                elif metric_name == 'CategoricalMDN':
                    metric = metrics.likelyhood.CategoricalMDN(min_val=data.min_v, max_val=data.max_v, **metric_param)
                elif metric_name == 'GMMMAE':
                    metric = metrics.regression.GMMMAE(**metric_param)
                elif metric_name == 'CategoricalMAE':
                    metric = metrics.regression.CategoricalMAE(min_val=data.min_v, max_val=data.max_v, **metric_param)
                elif metric_name == 'CRPS':
                    metric = metrics.prob_score.CRPS(**metric_param)
                elif metric_name == 'CategoricalCRPS':
                    metric = metrics.prob_score.CategoricalCRPS(min_val=data.min_v, max_val=data.max_v, **metric_param)
                elif metric_name == 'PICP':
                    metric = metrics.uncertainty.PICP(**metric_param)
                elif metric_name == 'CategoricalPICP':
                    metric = metrics.uncertainty.CategoricalPICP(min_val=data.min_v, max_val=data.max_v, **metric_param)
                elif metric_name == 'Interval':
                    metric = metrics.uncertainty.Interval(**metric_param)
                else:
                    raise NotImplementedError(metric_name)
                density_metrics.append(metric)

            eval_param = trainer_entry.get('eval_param', {})
            print('Eval loader:', eval_loader.name)
            metric_result = trainer.eval(eval_iter, eval_loader.name, **eval_param, density_metrics=density_metrics, 
                                         save_pred=load_models)
            if not load_models and metric_result > best_metric:
                trainer.save_models(train_loader.name)
                best_metric = metric_result
