import numpy as np
import torch
import torch.nn.functional as F

try:
    import scipy.sparse as sp
except ImportError:
    sp = None


def _to_dense_tensor(x):
    """
    将 scipy sparse、numpy array 或 torch tensor 转成 dense torch tensor。
    """
    if torch.is_tensor(x):
        return x.float()

    if sp is not None and sp.issparse(x):
        return torch.tensor(x.toarray(), dtype=torch.float32)

    return torch.tensor(np.asarray(x), dtype=torch.float32)


def _restore_adj_type(adj_new, adj_old):
    """
    尽量把增强后的邻接矩阵转回原来的类型，避免后续代码类型不匹配。
    """
    adj_np = adj_new.detach().cpu().numpy()

    if sp is not None and sp.issparse(adj_old):
        return sp.csr_matrix(adj_np)

    if isinstance(adj_old, np.ndarray):
        return adj_np

    if torch.is_tensor(adj_old):
        return adj_new.to(adj_old.device)

    return adj_np


def build_topk_graph(features, k=3):
    """
    根据节点特征余弦相似度构造 Top-k 相似图。
    features: [N, F]
    return: [N, N]
    """
    x = F.normalize(features, p=2, dim=1)
    sim = torch.mm(x, x.t())

    # 避免每个节点选到自己
    sim.fill_diagonal_(-1.0)

    values, indices = torch.topk(sim, k=k, dim=1)

    adj_sim = torch.zeros_like(sim)
    row = torch.arange(features.size(0)).unsqueeze(1).repeat(1, k)

    # 只保留非负相似度
    adj_sim[row, indices] = values.clamp(min=0.0)

    # 对称化，适配 Cora 这类无向图
    adj_sim = torch.maximum(adj_sim, adj_sim.t())

    return adj_sim


def enhance_adj(features, adj, k=3, alpha=0.3, tau=0.0, mode="add_prune"):
    """
    图结构增强模块。

    features: 训练节点特征矩阵
    adj: 原始训练邻接矩阵
    k: 每个节点补充的 Top-k 相似节点数量
    alpha: 学习结构的融合权重
    tau: 删除低相似度边的阈值
    mode:
        add: 只补充潜在边
        prune: 只删除低相似度边
        add_prune: 同时补边和删边
    """
    old_adj = adj

    features_t = _to_dense_tensor(features)
    adj_t = _to_dense_tensor(adj)

    features_t = features_t.float()
    adj_t = adj_t.float()

    x = F.normalize(features_t, p=2, dim=1)
    sim = torch.mm(x, x.t())

    adj_sim = build_topk_graph(features_t, k=k)
    adj_add = (adj_sim > 0).float()

    if mode == "add":
        # 只补充潜在边
        adj_new = torch.maximum(adj_t, adj_add)

    elif mode == "prune":
        # 只删除低相似度边
        mask = (sim >= tau).float()
        adj_new = adj_t * mask

    else:
        # 先删除低相似度边，再补充潜在边
        mask = (sim >= tau).float()
        adj_pruned = adj_t * mask
        adj_new = (1.0 - alpha) * adj_pruned + alpha * adj_add

    # 保留自连接
    adj_new.fill_diagonal_(1.0)

    return _restore_adj_type(adj_new, old_adj)
