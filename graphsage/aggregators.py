import random

import torch
import torch.nn as nn
from torch.autograd import Variable


class MeanAggregator(nn.Module):
    def __init__(self, features, cuda=False, gcn=False):
        super().__init__()
        self.features = features
        self.use_cuda = cuda
        self.gcn = gcn

    def forward(self, nodes, node_neighbors, sample_num=10):
        """
        node_neighbors:邻居集合列表
        sample_num:节点采样的邻居数上限
        """

        # 采样
        sample_neighbors = []
        if sample_num is None:
            # 使用原始邻居集合列表
            sample_neighbors = node_neighbors
        else:
            for node_neighbor in node_neighbors:
                if len(node_neighbor) >= sample_num:
                    # 采样
                    neighbor_set = set(random.sample(list(node_neighbor), sample_num))
                else:
                    neighbor_set = set(node_neighbor)
                sample_neighbors.append(neighbor_set)

        if self.gcn:
            sample_neighbors = [sample_neighbors[i] | {int(nodes[i])} for i in range(len(sample_neighbors))]

        # 邻居去重
        unique_neighbors_list = list(set.union(*sample_neighbors))
        unique_neighbors = {n:i for i,n in enumerate(unique_neighbors_list)}

        # 构建掩码矩阵：标记每个节点的采样邻居在“全局唯一邻居列表”中的位置
        # 列索引：对于每个节点的每个邻居，找出该邻居在 unique_nodes 字典中的列位置
        mask = Variable(torch.zeros(len(sample_neighbors),len(unique_neighbors)))
        # 行索引：对于每个节点的每个邻居，记录该节点在批次中的行号
        colum_indices = [unique_neighbors[n] for sample_neighbor in sample_neighbors for n in sample_neighbor]
        row_indices = [i for i in range(len(sample_neighbors)) for j in range(len(sample_neighbors[i]))]
        # 利用高级索引，将mask中对应位置全部置为1
        mask[row_indices, colum_indices] = 1
        if self.use_cuda:
            mask = mask.cuda()
        # 实现"平均值"聚合
        mask = mask.div(mask.sum(1, keepdim=True))

        # 提取唯一邻居特征张量
        node_ids = torch.LongTensor(unique_neighbors_list)
        if self.use_cuda:
            node_ids = node_ids.cuda()
        feature_matrix = self.features(node_ids)

        # 矩阵乘法特征聚合
        feats = mask.mm(feature_matrix)
        return feats






