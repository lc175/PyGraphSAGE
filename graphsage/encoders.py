import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F

class GraphsageEncoder(nn.Module):
    def __init__(self, features, feature_dim,
                 embed_dim, adj_lists, aggregator,
                 num_sample=10,
                 base_model=None, gcn=False, cuda=False,
                 feature_transform=False):
        super(GraphsageEncoder, self).__init__()
        self.features = features
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.adj_lists = adj_lists
        self.aggregator = aggregator
        self.num_sample = num_sample
        self.use_cuda = cuda
        self.gcn = gcn
        if base_model is not None:
            self.base_model = base_model

        self.aggregator.use_cuda = cuda

        self.weight = nn.Parameter(
            torch.FloatTensor(embed_dim, self.feature_dim if self.gcn else 2 * self.feature_dim))
        init.xavier_uniform_(self.weight)

    def forward(self, nodes):
        if torch.is_tensor(nodes):
            node_list = nodes.detach().cpu().tolist()
        else:
            node_list = [int(node) for node in nodes]

        neigh_feats = self.aggregator.forward(node_list, [self.adj_lists[int(node)] for node in node_list], self.num_sample)

        if not self.gcn:
            if isinstance(self.features, nn.Embedding):
                idx = torch.tensor(node_list, dtype=torch.long, device=self.features.weight.device)
                self_feats = self.features(idx)
            else:
                self_feats = self.features(node_list)
            combined = torch.cat([self_feats, neigh_feats], 1)
        else:
            combined = neigh_feats

        combined = F.relu(self.weight.mm(combined.t()))# 返回形状(embed_dim, batch_size)
        return combined










