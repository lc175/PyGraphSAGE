import torch
import torch.nn as nn
from torch.nn import init

class SAGE(nn.Module):
    def __init__(self, num_class, encoder):
        super(SAGE,self).__init__()
        self.encoder = encoder
        self.weights = nn.Parameter(torch.FloatTensor(num_class, encoder.embed_dim))
        init.xavier_uniform_(self.weights)

    def forward(self, nodes):
        embedding = self.encoder(nodes)
        scores = self.weights.mm(embedding)
        return scores.t()





