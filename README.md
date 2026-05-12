# SAGE Project

手动实现 GraphSAGE（Mean Aggregator）并基于 PyG 的 Planetoid 数据集接口进行数据加载与划分。

## 项目结构

```text
SAGE/
  graphsage/
    train.py          # 训练入口（多 seed、多次运行、早停、结果汇总）
    utils.py          # 数据加载（PyG Planetoid）、划分、随机种子、指标
    models.py         # GraphSAGE 分类头
    encoders.py       # GraphSAGE 编码器
    aggregators.py    # 邻居采样与均值聚合器
```

## 环境依赖

- Python 3.9+
- PyTorch
- PyTorch Geometric (`torch_geometric`)
- NumPy


## 数据说明

当前通过 PyG `Planetoid` 自动下载/读取：

- `cora`
- `citeseer`
- `pubmed`

默认数据根目录由 `--data_dir` 指定（默认 `../data`）。首次运行会自动下载。

## 快速开始

在 `SAGE/graphsage` 目录下运行。

### 1) Cora 单次快速验证

```bash
python train.py --dataset cora --data_dir ../data --runs 1 --epochs 5 --min_epochs 1 --patience 2 --no-cuda
```

### 2) Cora 多 seed 正式实验

```bash
python train.py --dataset cora --data_dir ../data --runs 10 --epochs 100 --min_epochs 20 --patience 20 --no-cuda
```

### 3) CiteSeer / PubMed

```bash
python train.py --dataset citeseer --data_dir ../data --runs 10 --epochs 100 --min_epochs 20 --patience 20 --no-cuda
python train.py --dataset pubmed --data_dir ../data --runs 10 --epochs 100 --min_epochs 20 --patience 20 --no-cuda
```

## 参数说明（train.py）

- `--dataset`: `cora` / `citeseer` / `pubmed`
- `--data_dir`: Planetoid 数据根目录（默认 `../data`）
- `--no-cuda`: 禁用 CUDA
- `--seed`: 初始随机种子
- `--runs`: 运行次数（每次 seed = seed + run）
- `--epochs`: 最大训练轮数
- `--min_epochs`: 启用早停前最少训练轮数
- `--patience`: 早停耐心值
- `--batch_size`: 批大小
- `--lr`: 学习率
- `--weight_decay`: 权重衰减
- `--hidden`: 编码器隐藏维度
- `--sample_l1`: 第 1 层邻居采样数
- `--sample_l2`: 第 2 层邻居采样数
- `--random_split`: 使用随机划分（默认使用 Planetoid 官方划分）
- `--test_size` / `--val_size`: 随机划分时生效

## 输出格式

训练日志包含：

- 过程日志（稀疏打印）：
  - `EPOCH ... train_loss=... val_loss=... val_acc=...`
- 每次运行结果：
  - `RUN seed=... best_epoch=... val_loss=... val_acc=... test_loss=... test_acc=... avg_batch_time=...`
- 多次运行汇总：
  - `SUMMARY model=GraphSAGE dataset=... runs=... test_loss_mean=... test_loss_std=... test_acc_mean=... test_acc_std=...`

## 常见问题

### 1) `ModuleNotFoundError: No module named 'torch_geometric'`

说明当前环境未安装 PyG。请按 PyG 官方安装说明安装与本机 PyTorch/CUDA 匹配版本。

### 2) CPU 可以跑，直接运行报 CUDA 相关错误

先加 `--no-cuda` 验证流程；若 GPU 运行报错，通常是设备不一致或环境版本不匹配。

### 3) 指标偏低

优先检查：

- 是否使用了正确数据集与官方划分
- 学习率、batch size、采样数是否合理
- 是否与对比模型使用了统一实验口径（seed/runs/早停规则）

## 备注

本项目重点在手动实现 GraphSAGE 核心流程（采样 + 聚合 + 编码 + 分类）与可复现实验框架（多 seed、多次运行、统一输出）。
