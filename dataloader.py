import math

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.utils import shuffle


class SlidingWindowDataset(Dataset):
    def __init__(self, samples, num_samples, hists, prop, window_size, extra_indices=[],
                 his_samples=None, his_num_samples=None, his_hists=None):
        super().__init__()
        self.name = f'SlidingWindowDataset-p{prop}-w{window_size}-i{",".join(map(str, extra_indices))}'
        longest_dist = max(0, window_size, *extra_indices)
        assert longest_dist <= len(samples), 'Not enough length of samples'
        hists = list(hists)

        if his_samples is not None and window_size > 1:
            samples = his_samples[-longest_dist+1:] + samples
            num_samples = his_num_samples[-longest_dist+1:] + num_samples
            hists = list(his_hists[-longest_dist+1:]) + hists
        samples = [[samples[i-j] for j in extra_indices] + samples[i-window_size:i] 
                   for i in range(longest_dist, len(samples))]
        num_samples = [[num_samples[i-j] for j in extra_indices] + num_samples[i-window_size:i] 
                       for i in range(longest_dist, len(num_samples))]
        hists = [[hists[i-j] for j in extra_indices] + hists[i-window_size:i] 
                 for i in range(longest_dist, len(hists))]

        if prop < 1.0:
            samples, num_samples, hists = shuffle(samples, num_samples, hists)
            num_items = int(len(samples) * prop)
            samples, num_samples, hists = samples[:num_items], num_samples[:num_items], hists[:num_items]
        self.samples = samples
        self.num_samples = num_samples
        self.hists = hists

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        # A list with length num_roads, each road possess uneven number of values.
        sample = self.samples[index]
        # An 1D list with length num_roads, recording the number of valid samples each node have.
        num_sample = self.num_samples[index]
        # An 2D array with shape (num_nodes, nbins).
        hist = self.hists[index]

        return sample, num_sample, hist

    @staticmethod
    def collate_fn(batch):
        _, num_samples, hists = zip(*batch)
        max_num_samples = max(int(np.max(num_samples)), 1)

        padded_samples = []
        for window, num_sample_window, _ in batch:
            padded_window = []
            for sample, num_sample in zip(window, num_sample_window):
                sample = [(row * math.ceil(max_num_samples / num_sample_row))[:max_num_samples]
                          if num_sample_row > 0 else [-1] * max_num_samples
                          for row, num_sample_row in zip(sample, num_sample)]
                padded_window.append(sample)
            padded_samples.append(padded_window)

        padded_samples = torch.tensor(padded_samples).float()  # (B, window_size, num_roads, num_samples)
        num_samples = torch.tensor(num_samples).float()  # (B, window_size, num_roads)
        hists = torch.from_numpy(np.array(hists)).float()  # (B, window_size, num_roads, nbins)

        return padded_samples, num_samples, hists
