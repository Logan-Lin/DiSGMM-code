from .trainer import *


class HistoricalAvgTrainer(Trainer):
    def __init__(self, V, **kwargs):
        super().__init__(f'HistoricalAvgTrainer', **kwargs)
        self.V = V

    def train(self, train_iter, *_, **__):
        masker, predictor = self.models
        historical_samples = [[] for _ in range(self.V)]

        for batch in tqdm(train_iter, desc='-->Traversing', leave=False):
            samples, num_samples, hists = [item.to(self.device) for item in batch]  
            samples, num_samples, hists = masker(samples, num_samples, hists)
            samples = samples.squeeze(1)  # (B, V, N)
            num_samples = num_samples.squeeze(1)  # (B, V)
            for b in range(samples.size(0)):
                for v in range(samples.size(1)):
                    historical_samples[v].append(samples[b, v, :num_samples[b, v].long()])
        
        historical_samples = [torch.cat(row) for row in historical_samples]
        predictor.fit(historical_samples)

    def _estimate(self, batch, *_, **__):
        masker, predictor = self.models
        samples, num_samples, hists = [item.to(self.device) for item in batch]  
        m_samples, m_num_samples, m_hists = masker(samples, num_samples, hists)
        density = predictor(m_samples, m_num_samples, m_hists)
        return density, [samples, num_samples]