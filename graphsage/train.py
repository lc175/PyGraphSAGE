import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from aggregators import MeanAggregator
from encoders import GraphsageEncoder
from models import SAGE
from utils import (
    accuracy_from_logits,
    load_cora,
    load_planetoid,
    load_pubmed,
    set_seed,
    split_nodes,
)


def build_model(feat_data, adj_lists, num_classes, hidden_dim, num_sample_l1, num_sample_l2, use_cuda):
    num_nodes, num_feats = feat_data.shape

    features = nn.Embedding(num_nodes, num_feats)
    features.weight = nn.Parameter(torch.FloatTensor(feat_data), requires_grad=False)
    if use_cuda:
        features = features.cuda()

    agg1 = MeanAggregator(features, cuda=use_cuda, gcn=True)
    enc1 = GraphsageEncoder(
        features,
        feature_dim=num_feats,
        embed_dim=hidden_dim,
        adj_lists=adj_lists,
        aggregator=agg1,
        num_sample=num_sample_l1,
        gcn=True,
        cuda=use_cuda,
    )
    if use_cuda:
        enc1 = enc1.cuda()

    agg2 = MeanAggregator(lambda nodes: enc1(nodes).t(), cuda=use_cuda)
    enc2 = GraphsageEncoder(
        lambda nodes: enc1(nodes).t(),
        feature_dim=enc1.embed_dim,
        embed_dim=hidden_dim,
        adj_lists=adj_lists,
        aggregator=agg2,
        num_sample=num_sample_l2,
        base_model=enc1,
        gcn=True,
        cuda=use_cuda,
    )

    model = SAGE(num_classes, enc2)
    if use_cuda:
        model = model.cuda()

    return model, enc1


def evaluate(model, nodes, labels, use_cuda):
    model.eval()
    with torch.no_grad():
        logits = model.forward(nodes)
        labels_t = torch.LongTensor(labels[np.array(nodes)].squeeze())
        if use_cuda:
            labels_t = labels_t.cuda()
        loss = nn.CrossEntropyLoss()(logits, labels_t)
        micro_f1 = accuracy_from_logits(logits, labels_t)
    return loss.item(), micro_f1


def train_one_run(args, run_seed):
    set_seed(run_seed)
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()

    if args.dataset.lower() == "cora":
        feat_data, labels, adj_lists, train_nodes, val_nodes, test_nodes = load_cora(args.data_dir)
        num_classes = 7
    elif args.dataset.lower() == "pubmed":
        feat_data, labels, adj_lists, train_nodes, val_nodes, test_nodes = load_pubmed(args.data_dir)
        num_classes = 3
    elif args.dataset.lower() == "citeseer":
        feat_data, labels, adj_lists, train_nodes, val_nodes, test_nodes = load_planetoid("citeseer", args.data_dir)
        num_classes = int(labels.max()) + 1
    else:
        raise ValueError("dataset must be 'cora', 'citeseer' or 'pubmed'")

    model, enc1 = build_model(
        feat_data=feat_data,
        adj_lists=adj_lists,
        num_classes=num_classes,
        hidden_dim=args.hidden,
        num_sample_l1=args.sample_l1,
        num_sample_l2=args.sample_l2,
        use_cuda=use_cuda,
    )

    use_random_split = args.random_split and (not args.official_split)
    if use_random_split:
        num_nodes = feat_data.shape[0]
        train_nodes, val_nodes, test_nodes = split_nodes(
            num_nodes=num_nodes,
            test_size=args.test_size,
            val_size=args.val_size,
            seed=run_seed,
        )

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_counter = 0
    times = []

    for epoch in range(args.epochs):
        model.train()
        np.random.shuffle(train_nodes)

        epoch_loss = 0.0
        step_count = 0
        for start in range(0, len(train_nodes), args.batch_size):
            batch_nodes = train_nodes[start:start + args.batch_size]
            if not batch_nodes:
                continue

            labels_t = torch.LongTensor(labels[np.array(batch_nodes)])
            if use_cuda:
                labels_t = labels_t.cuda()

            t0 = time.time()
            optimizer.zero_grad()
            logits = model.forward(batch_nodes)
            loss = criterion(logits, labels_t.squeeze())
            loss.backward()
            optimizer.step()
            times.append(time.time() - t0)

            epoch_loss += loss.item()
            step_count += 1

        val_loss, val_f1 = evaluate(model, val_nodes, labels, use_cuda)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            bad_counter = 0
        else:
            bad_counter += 1

        avg_train_loss = epoch_loss / max(1, step_count)
        should_log = (epoch == 0) or ((epoch + 1) % 10 == 0) or (epoch + 1 == args.epochs)
        if should_log:
            print("EPOCH {:03d} train_loss={:.4f} val_loss={:.4f} val_f1={:.4f}".format(
                epoch + 1, avg_train_loss, val_loss, val_f1
            ))

        if epoch + 1 >= args.min_epochs and bad_counter >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if use_cuda:
            model.cuda()

    val_loss, val_f1 = evaluate(model, val_nodes, labels, use_cuda)
    test_loss, test_f1 = evaluate(model, test_nodes, labels, use_cuda)

    return {
        "seed": run_seed,
        "best_epoch": best_epoch,
        "val_loss": val_loss,
        "val_f1": val_f1,
        "test_loss": test_loss,
        "test_f1": test_f1,
        "avg_batch_time": float(np.mean(times)) if times else 0.0,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cora", help="Dataset name: cora/citeseer/pubmed")
    parser.add_argument("--data_dir", type=str, default="../data", help="Root directory for Planetoid datasets")
    parser.add_argument("--no-cuda", action="store_true", default=False, help="Disables CUDA training.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--runs", type=int, default=10, help="Number of random seeds to run.")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs.")
    parser.add_argument("--min_epochs", type=int, default=20, help="Minimum epochs before early stopping.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--batch_size", type=int, default=256, help="Fixed batch size per step.")
    parser.add_argument("--lr", type=float, default=0.7, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay.")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden size for GraphSAGE encoder.")
    parser.add_argument("--sample_l1", type=int, default=5, help="Neighbors sampled at layer 1.")
    parser.add_argument("--sample_l2", type=int, default=5, help="Neighbors sampled at layer 2.")
    parser.add_argument("--test_size", type=int, default=1000, help="Number of test nodes.")
    parser.add_argument("--val_size", type=int, default=500, help="Number of validation nodes.")
    parser.add_argument("--random_split", action="store_true", default=True, help="Use random split instead of official Planetoid masks.")
    parser.add_argument("--official_split", action="store_true", default=False, help="Use official Planetoid masks.")
    return parser.parse_args()


def main():
    args = parse_args()
    results = []

    for run in range(args.runs):
        run_seed = args.seed + run
        result = train_one_run(args, run_seed)
        results.append(result)
        print("RUN seed={seed} best_epoch={best_epoch} val_loss={val_loss:.4f} val_f1={val_f1:.4f} test_loss={test_loss:.4f} test_f1={test_f1:.4f} avg_batch_time={avg_batch_time:.4f}".format(**result))

    print(
        "SUMMARY model=GraphSAGE dataset={} runs={} test_loss_mean={:.4f} test_loss_std={:.4f} test_f1_mean={:.4f} test_f1_std={:.4f}".format(
            args.dataset,
            args.runs,
            np.mean([r["test_loss"] for r in results]),
            np.std([r["test_loss"] for r in results]),
            np.mean([r["test_f1"] for r in results]),
            np.std([r["test_f1"] for r in results]),
        )
    )


if __name__ == "__main__":
    main()
