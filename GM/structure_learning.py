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
    注意：该实现适合 Cora / Citeseer 等中小图。
    Flickr 不建议直接使用全量 dense GSL。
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


def _labels_to_tensor(labels, device):
    """
    将 labels 转成一维 LongTensor。
    支持 numpy / list / torch tensor / one-hot labels。
    """
    if labels is None:
        return None

    if torch.is_tensor(labels):
        labels_t = labels.detach()
    else:
        labels_t = torch.tensor(np.asarray(labels))

    if labels_t.dim() > 1:
        labels_t = labels_t.argmax(dim=1)

    return labels_t.long().view(-1).to(device)


def build_topk_graph(features, k=3, min_sim=0.1):
    """
    根据节点特征余弦相似度构造 Top-k 相似图。

    features: [N, F]
    k: 每个节点最多保留 k 个相似节点
    min_sim: 相似度阈值，低于该值的候选边不保留

    return: [N, N]，边权为余弦相似度，不是 0/1 硬边。
    """
    n = features.size(0)

    if n <= 1:
        return torch.zeros((n, n), dtype=torch.float32, device=features.device)

    k = min(k, n - 1)

    x = F.normalize(features, p=2, dim=1)
    sim = torch.mm(x, x.t())

    # 避免每个节点选到自己
    sim.fill_diagonal_(-1.0)

    values, indices = torch.topk(sim, k=k, dim=1)

    # 只保留非负相似度，并加入相似度阈值过滤
    values = values.clamp(min=0.0)
    valid = values >= min_sim

    adj_sim = torch.zeros_like(sim)

    row = torch.arange(n, device=features.device).unsqueeze(1).repeat(1, k)
    adj_sim[row[valid], indices[valid]] = values[valid]

    # 对称化，适配 Cora / Citeseer 这类无向图
    adj_sim = torch.maximum(adj_sim, adj_sim.t())

    # 不在候选相似图中保留自环
    adj_sim.fill_diagonal_(0.0)

    return adj_sim


def _build_limited_add_edges(
    adj_t,
    adj_sim,
    alpha=0.1,
    max_add_ratio=0.2,
    labels=None,
    label_consistent=False,
):
    """
    从候选相似边 adj_sim 中筛选新增边。

    约束：
    1. 只补原图不存在的边；
    2. 新增边数量不超过原始边数量的 max_add_ratio；
    3. 新增边权重为 alpha * similarity，不直接赋值为 1。
    """
    n = adj_t.size(0)
    device = adj_t.device

    offdiag = ~torch.eye(n, dtype=torch.bool, device=device)

    # 原始边数量：不统计自环；按无向边 pair 统计
    orig_edge_entries = ((adj_t > 0) & offdiag).sum().item()
    orig_edge_pairs = max(int(orig_edge_entries // 2), 1)

    max_add_edges = int(orig_edge_pairs * max_add_ratio)

    # 只考虑原图中不存在的边
    candidate = (adj_sim > 0) & (adj_t <= 0)

    labels_t = _labels_to_tensor(labels, device)

    if label_consistent and labels_t is not None:
        if labels_t.numel() == n:
            same_label = labels_t.unsqueeze(0).eq(labels_t.unsqueeze(1))
            candidate = candidate & same_label
            print("[GSL] label-consistent constraint enabled.")
        else:
            print(
                f"[GSL Warning] label_consistent=True, but labels length "
                f"{labels_t.numel()} != node number {n}. Disable label constraint."
            )

    elif label_consistent and labels_t is None:
        print("[GSL Warning] label_consistent=True, but labels=None. Disable label constraint.")

    # 只取上三角，避免无向边重复统计
    triu_mask = torch.triu(torch.ones_like(candidate, dtype=torch.bool), diagonal=1)
    candidate = candidate & triu_mask

    scores = adj_sim * candidate.float()
    candidate_num = int((scores > 0).sum().item())

    adj_add = torch.zeros_like(adj_t)

    if candidate_num > 0 and max_add_edges > 0:
        num_add = min(candidate_num, max_add_edges)

        flat_scores = scores.reshape(-1)
        top_values, top_indices = torch.topk(flat_scores, k=num_add)

        row_idx = top_indices // n
        col_idx = top_indices % n

        # 软权重补边：不是直接赋值为 1
        edge_weight = alpha * top_values

        adj_add[row_idx, col_idx] = edge_weight
        adj_add[col_idx, row_idx] = edge_weight

    added_edges = int(((adj_add > 0).sum().item()) // 2)

    print(
        f"[GSL] original undirected edges={orig_edge_pairs}, "
        f"candidate add edges={candidate_num}, "
        f"limited add edges={added_edges}, "
        f"max_add_ratio={max_add_ratio}"
    )

    return adj_add


def enhance_adj(
    features,
    adj,
    k=3,
    alpha=0.1,
    tau=0.0,
    mode="add",
    min_sim=0.1,
    max_add_ratio=0.2,
    labels=None,
    label_consistent=False,
):
    """
    图结构增强模块。

    features: 节点特征矩阵
    adj: 原始邻接矩阵
    k: 每个节点补充的 Top-k 相似节点数量
    alpha: 新增边权重缩放系数
    tau: prune 阈值
    mode:
        add: 只补充潜在边
        prune: 只删除低相似度边
        add_prune: 先剪枝，再补边
    min_sim:
        新增边最低相似度阈值
    max_add_ratio:
        新增边数量最多占原始边数量的比例

    重要：
    - add 模式不再把候选边直接置为 1；
    - 新增边使用 alpha * similarity；
    - 新增边数量受 max_add_ratio 限制。
    """
    old_adj = adj

    features_t = _to_dense_tensor(features).float()
    adj_t = _to_dense_tensor(adj).float()

    # 特征相似度
    x = F.normalize(features_t, p=2, dim=1)
    sim = torch.mm(x, x.t())

    # 自环相似度设为 1，避免 prune 模式删掉自环
    sim.fill_diagonal_(1.0)

    # Top-k 相似图，边权为余弦相似度
    adj_sim = build_topk_graph(features_t, k=k, min_sim=min_sim)

    # 构造受限新增边
    adj_add = _build_limited_add_edges(
        adj_t=adj_t,
        adj_sim=adj_sim,
        alpha=alpha,
        max_add_ratio=max_add_ratio,
        labels=labels,
        label_consistent=label_consistent,
    )

    if mode == "add":
        # 原始边保持不变，只加入软权重新增边
        adj_new = torch.maximum(adj_t, adj_add)

    elif mode == "prune":
        # 剪枝只作用于原始边
        mask = (sim >= tau).float()
        adj_new = adj_t * mask

    else:
        # add_prune：先剪枝，再补边
        mask = (sim >= tau).float()
        adj_pruned = adj_t * mask
        adj_new = torch.maximum(adj_pruned, adj_add)

    # 不在 GSL 阶段强制添加自环，避免把训练图边权总和大幅放大。
    # GCN/SGC 的归一化阶段通常会自行处理自环。
    # adj_new.fill_diagonal_(1.0)

    before_edges = float(adj_t.sum().item())
    after_edges = float(adj_new.sum().item())

    print(f"[GSL] edge-weight sum before={before_edges:.4f}, after={after_edges:.4f}")

    return _restore_adj_type(adj_new, old_adj)


# 兼容 main_nc.py 里的函数查找顺序
apply_gsl = enhance_adj
apply_feature_gsl = enhance_adj