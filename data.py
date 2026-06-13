import os
from datetime import timedelta
import pickle
from collections import defaultdict

import pandas as pd
import numpy as np
from tqdm import trange, tqdm
import networkx as nx
import networkx.algorithms.community as nx_comm

from datetime import timedelta

from utils import create_if_noexists


class Data:
    def __init__(self, name, data_dir, cache_dir, **kwargs):
        self.name = name
        self.data_dir = data_dir
        self.cache_dir = os.path.join(cache_dir, 'stochastic-weight-completion', self.name)

        self.data_path = os.path.join(self.data_dir, f'{self.name}.h5')
        self.meta_data_dir = os.path.join(self.cache_dir, 'meta')
        create_if_noexists(self.meta_data_dir)

        # Start and end time of trajectories, the total travel length, and the driver ID.
        self.velocities = pd.read_hdf(self.data_path, key='velocity')
        self.min_v, self.max_v = self.velocities['velocity'].min(), self.velocities['velocity'].max()
        # Length, level, and coordinate of each road segment.
        self.roads = pd.read_hdf(self.data_path, key='road')
        self.edges = pd.read_hdf(self.data_path, key='edge')
        self.num_roads = self.roads['road'].drop_duplicates().shape[0]

    def dump_samples(self, span_length):
        """ 
        Gather dynamic graph samples and dump into file. 

        :param span_length: the length of time span (minutes) each step of graph covers. 
        :param set_index: index indicating whether to dump train (0), validation (1), or test (2) set.
        """
        trip_time_min = self.velocities['time'].min()
        trip_time_max = self.velocities['time'].max()
        time_span = trip_time_max - trip_time_min
        total_minute = time_span.total_seconds() / 60

        num_spans = total_minute / span_length
        final = {}
        for i in trange(int(num_spans), desc='Travering spans'):
            final[i] = defaultdict(list)
            _v_df = self.velocities[self.velocities['time'].between(trip_time_min + timedelta(minutes=i * span_length),
                                                                    trip_time_min + timedelta(minutes=(i + 1) * span_length))]
            for _, row in _v_df.iterrows():
                key = int(row['road'])
                final[i][key].append(row['velocity'])

        num_spans = total_minute / span_length
        num_roads = len(self.roads['road'])

        sample_num_list = []
        for value in final.values():
            for key in value.keys():
                sample_num_list.append(len(value[key]))
        # max_sample_num = max(sample_num_list)
        samples = []
        for i in range(int(num_spans)):
            samples.append([])

        for i in samples:
            for j in range(num_roads):
                i.append([])

        num_samples = []
        for i in range(int(num_spans)):
            num_samples.append([])

        for i in num_samples:
            for j in range(num_roads):
                i.append([])

        for i in trange(int(num_spans), desc='Gathering samples'):
            for j in range(num_roads):
                num_samples[i][j] = 0
                if j in final[i]:
                    for v in final[i][j]:
                        samples[i][j].append(v)
                        num_samples[i][j] += 1

        total_set_size = len(samples)
        set_split_ratio = [0, 0.6, 0.8, 1.0]
        for i in range(3):
            meta_name = f'samples_span{span_length}_set{i}.pkl'
            set_start, set_end = int(total_set_size * set_split_ratio[i]), int(total_set_size * set_split_ratio[i+1])
            with open(os.path.join(self.meta_data_dir, meta_name), 'wb') as fp:
                pickle.dump([samples[set_start:set_end], num_samples[set_start:set_end]], fp)

    def load_samples(self, span_length, set_index):
        meta_name = f'samples_span{span_length}_set{set_index}.pkl'
        with open(os.path.join(self.meta_data_dir, meta_name), 'rb') as fp:
            samples, num_samples = pickle.load(fp)
        return samples, num_samples

    def dump_hists(self, span_length, nbins):
        for set_index in range(3):
            hists = []
            samples, num_samples = self.load_samples(span_length, set_index)
            for sample_span, num_sample_span in zip(samples, num_samples):
                hists.append([np.histogram(sample_node, bins=nbins, range=(self.min_v, self.max_v))[0] / max(num_sample_node, 1)
                              for sample_node, num_sample_node in zip(sample_span, num_sample_span)])
            hists = np.array(hists)  # (T, V, N)
            np.save(os.path.join(self.meta_data_dir, f'hists_span{span_length}_n{nbins}_set{set_index}.npy'), hists)

    def load_hists(self, span_length, nbins, set_index):
        return np.load(os.path.join(self.meta_data_dir, f'hists_span{span_length}_n{nbins}_set{set_index}.npy'))

    def get_edges(self):
        return self.edges.to_numpy().astype(int).T

    def get_adj(self):
        adj = np.zeros((self.num_roads, self.num_roads))
        for edge in self.get_edges().T:
            adj[edge[0], edge[1]] = 1.
        return adj

    def dump_roadnet_partition(self, method, **kwargs):
        edges = self.get_edges().T  # (E, 2)
        nx_graph = nx.DiGraph()
        nx_graph.add_nodes_from(range(self.num_roads))
        nx_graph.add_edges_from(edges)

        part_map = np.zeros(self.num_roads)
        if method == 'louvain':
            communities = nx_comm.louvain_communities(nx_graph, **kwargs)
            for comm_i, comm in enumerate(communities):
                part_map[list(comm)] = comm_i
        else:
            raise NotImplementedError(method)

        print('Number of partitions:', np.max(part_map) + 1)
        kwargs_str = '-'.join([f'{v}' for kw, v in kwargs.items()])
        np.save(os.path.join(self.meta_data_dir, f'partition_{method}_{kwargs_str}.npy'), part_map)

    def load_roadnet_partition(self, method, **kwargs):
        kwargs_str = '-'.join([f'{v}' for kw, v in kwargs.items()])
        return np.load(os.path.join(self.meta_data_dir, f'partition_{method}_{kwargs_str}.npy'))


if __name__ == '__main__':
    import json
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('-c', '--config', help='name of the config file to use', type=str, required=True)
    args = parser.parse_args()
    with open(f'configs/{args.config}.json', 'r') as fp:
        config = json.load(fp)

    data = Data(**config['dataset'])

    for meta_entry in config['metas']:
        meta_domain = meta_entry['domain']
        meta_config = meta_entry.get('config', {})
        if meta_domain == 'samples':
            data.dump_samples(**meta_config)
        elif meta_domain == 'partition':
            data.dump_roadnet_partition(**meta_config)
        elif meta_domain == 'hists':
            data.dump_hists(**meta_config)
        else:
            raise NotImplementedError(meta_domain)
