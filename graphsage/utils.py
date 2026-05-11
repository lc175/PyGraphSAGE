import random
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_adj_lists(edge_index, num_nodes):
    adj_lists = defaultdict(set)
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    for s, d in zip(src, dst):
        adj_lists[int(s)].add(int(d))
        adj_lists[int(d)].add(int(s))
    for node in range(num_nodes):
        _ = adj_lists[node]
    return adj_lists


def load_planetoid(dataset_name, root_dir="../data"):
    dataset_alias = {
        "cora": "Cora",
        "citeseer": "CiteSeer",
        "pubmed": "PubMed",
    }
    ds_name = dataset_alias.get(str(dataset_name).lower(), dataset_name)
    dataset = Planetoid(root=f"{root_dir}/{str(dataset_name).lower()}", name=ds_name, transform=NormalizeFeatures())
    data = dataset[0]

    feat_data = data.x.cpu().numpy().astype(np.float32)
    labels = data.y.cpu().numpy().reshape(-1, 1).astype(np.int64)
    adj_lists = _build_adj_lists(data.edge_index, data.num_nodes)

    train_nodes = data.train_mask.nonzero(as_tuple=False).view(-1).cpu().numpy().tolist()
    val_nodes = data.val_mask.nonzero(as_tuple=False).view(-1).cpu().numpy().tolist()
    test_nodes = data.test_mask.nonzero(as_tuple=False).view(-1).cpu().numpy().tolist()

    return feat_data, labels, adj_lists, train_nodes, val_nodes, test_nodes


def load_cora(data_dir=None):
    return load_planetoid("cora", root_dir=data_dir or "../data")


def load_pubmed(data_dir=None):
    return load_planetoid("pubmed", root_dir=data_dir or "../data")


def split_nodes(num_nodes, test_size=1000, val_size=500, seed=1):
    rng = np.random.RandomState(seed)
    rand_indices = rng.permutation(num_nodes)
    test_nodes = rand_indices[:test_size].tolist()
    val_nodes = rand_indices[test_size:test_size + val_size].tolist()
    train_nodes = rand_indices[test_size + val_size:].tolist()
    return train_nodes, val_nodes, test_nodes


def accuracy_from_logits(logits, labels_1d):
    pred = logits.argmax(dim=1).detach().cpu().numpy()
    gold = labels_1d.detach().cpu().numpy()
    return float((pred == gold).mean())
