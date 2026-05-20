import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx

from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from matplotlib.lines import Line2D


ROOT = Path(".")
SAVE_DIR = ROOT / "save" / "GSL_GCond"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TAG = "best"

# =========================
# 可调参数
# =========================
SEED = 15

# 每个数据集最多可视化多少个节点。
# 如果你觉得还是多，可以改成 40 或 30。
MAX_VIS_NODES = 60

# 每个节点保留 top-k 条边用于画图。
# 数值越小，图越稀疏。
TOPK = 2

# 是否只保留互为 top-k 的边。
# True 会更稀疏、更干净；False 会稍微连通一些。
MUTUAL_TOPK = False


FILES = {
    "cora": {
        "adj": SAVE_DIR / f"adj_cora_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
        "feat": SAVE_DIR / f"feat_cora_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
        "label": SAVE_DIR / f"label_cora_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
    },
    "citeseer": {
        "adj": SAVE_DIR / f"adj_citeseer_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
        "feat": SAVE_DIR / f"feat_citeseer_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
        "label": SAVE_DIR / f"label_citeseer_gsl_1.0_modeadd_k3_alpha0.3_tau0.0_seed15_{TAG}.pt",
    },
}


def set_paper_style():
    """
    设置论文风格绘图参数。
    """
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 11,

        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def load_tensor(path):
    """
    加载 .pt 文件。
    使用 weights_only=True 避免 torch.load 的 FutureWarning。
    如果你的 PyTorch 版本较旧，不支持 weights_only，会自动回退。
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        x = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        x = torch.load(path, map_location="cpu")

    if torch.is_tensor(x):
        if x.is_sparse:
            x = x.to_dense()
        return x.detach().cpu()

    raise TypeError(f"Unsupported file content: {path}")


def balanced_subsample_indices(labels, max_nodes=60, seed=15):
    """
    按类别均衡采样节点，避免某些类别被完全采没。

    labels: torch.Tensor, shape [N]
    返回: torch.LongTensor，采样后的节点下标
    """
    labels_np = labels.cpu().numpy()
    n = len(labels_np)

    if n <= max_nodes:
        return torch.arange(n, dtype=torch.long)

    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(labels_np).tolist())

    selected = []

    # 每类基础采样数量
    base_per_class = max(1, max_nodes // len(classes))

    for c in classes:
        idx_c = np.where(labels_np == c)[0]
        rng.shuffle(idx_c)

        take = min(base_per_class, len(idx_c))
        selected.extend(idx_c[:take].tolist())

    selected = list(dict.fromkeys(selected))

    # 如果还没达到 max_nodes，从剩余节点中补齐
    if len(selected) < max_nodes:
        remaining = np.array([i for i in range(n) if i not in set(selected)])
        rng.shuffle(remaining)

        need = max_nodes - len(selected)
        selected.extend(remaining[:need].tolist())

    # 如果超过 max_nodes，截断
    selected = selected[:max_nodes]

    # 排序可以让邻接矩阵切片更稳定
    selected = sorted(selected)

    return torch.tensor(selected, dtype=torch.long)


def subsample_data(adj, feat, labels, max_nodes=60, seed=15):
    """
    对 adj、feat、labels 同步采样。
    """
    idx = balanced_subsample_indices(labels, max_nodes=max_nodes, seed=seed)

    adj_sub = adj[idx][:, idx]
    feat_sub = feat[idx]
    labels_sub = labels[idx]

    return adj_sub, feat_sub, labels_sub, idx


def build_topk_graph(adj, labels, topk=2, mutual=False):
    """
    dense weighted adjacency -> sparse graph for visualization.

    因为 GCond / GSL-GCond 的 synthetic adjacency 通常是 dense weighted，
    直接画会非常乱，所以这里只保留每个节点 top-k 条边。
    """
    adj = adj.clone().float()
    n = adj.shape[0]

    adj.fill_diagonal_(0)

    labels = labels.cpu().long()

    topk_sets = []

    for i in range(n):
        k = min(topk, n - 1)
        values, indices = torch.topk(adj[i], k=k)

        neigh = set()
        for v, j in zip(values.tolist(), indices.tolist()):
            if v > 0:
                neigh.add(int(j))

        topk_sets.append(neigh)

    G = nx.Graph()

    for i in range(n):
        G.add_node(i, label=int(labels[i]))

    for i in range(n):
        for j in topk_sets[i]:
            if mutual and i not in topk_sets[j]:
                continue

            w = float(max(adj[i, j], adj[j, i]))

            if w > 0:
                G.add_edge(i, j, weight=w)

    return G


def normalize(values, lo=0.15, hi=0.8):
    """
    把边权归一化到画图线宽范围。
    """
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    vmin, vmax = values.min(), values.max()

    if vmax - vmin < 1e-12:
        return np.full_like(values, (lo + hi) / 2)

    return lo + (values - vmin) / (vmax - vmin) * (hi - lo)


def panel_title(ax, text):
    """
    把小标题放到子图下方，更像论文里的 panel caption。
    """
    ax.text(
        0.5,
        -0.08,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )


def plot_graph(ax, adj, labels, title, cmap, norm):
    labels_np = labels.cpu().numpy()

    G = build_topk_graph(
        adj,
        labels,
        topk=TOPK,
        mutual=MUTUAL_TOPK,
    )

    pos = nx.spring_layout(
        G,
        seed=SEED,
        weight="weight",
        iterations=250,
    )

    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    edge_widths = normalize(edge_weights, lo=0.15, hi=0.7)

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        width=edge_widths,
        alpha=0.22,
        edge_color="0.25",
    )

    # 兼容旧版 networkx：
    # 不再把 norm 参数传给 draw_networkx_nodes，
    # 而是提前把 label 转成颜色。
    node_colors = [cmap(norm(labels_np[i])) for i in G.nodes()]

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=36,
        linewidths=0.25,
        edgecolors="white",
        alpha=0.95,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)

    panel_title(ax, title)


def plot_tsne(ax, feat, labels, title, cmap, norm):
    x = feat.cpu().numpy()
    y = labels.cpu().numpy()

    x = StandardScaler().fit_transform(x)

    n = x.shape[0]

    if n <= 3:
        raise ValueError("t-SNE needs more than 3 samples.")

    perplexity = min(20, max(2, (n - 1) // 3))
    perplexity = min(perplexity, n - 1)

    tsne = TSNE(
        n_components=2,
        random_state=SEED,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    )

    z = tsne.fit_transform(x)

    point_colors = [cmap(norm(int(label))) for label in y]

    ax.scatter(
        z[:, 0],
        z[:, 1],
        c=point_colors,
        s=18,
        alpha=0.92,
        linewidths=0.25,
        edgecolors="white",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("0.35")

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.35,
        alpha=0.25,
    )

    panel_title(ax, title)


def make_class_legend(labels_all, cmap, norm, max_classes=10):
    classes = sorted(set(int(x) for x in labels_all))
    handles = []

    for c in classes[:max_classes]:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=5,
                markerfacecolor=cmap(norm(c)),
                markeredgecolor="white",
                markeredgewidth=0.3,
                label=f"Class {c}",
            )
        )

    return handles


def main():
    set_paper_style()

    data = {}

    for dataset, files in FILES.items():
        adj = load_tensor(files["adj"])
        feat = load_tensor(files["feat"])
        label = load_tensor(files["label"]).long().view(-1)

        print(f"[LOAD] {dataset}")
        print(f"  original adj:   {tuple(adj.shape)}")
        print(f"  original feat:  {tuple(feat.shape)}")
        print(f"  original label: {tuple(label.shape)}")
        print(f"  original classes: {sorted(label.unique().tolist())}")

        adj_sub, feat_sub, label_sub, idx = subsample_data(
            adj,
            feat,
            label,
            max_nodes=MAX_VIS_NODES,
            seed=SEED,
        )

        print(f"  visualized nodes: {len(idx)} / {len(label)}")
        print(f"  visualized classes: {sorted(label_sub.unique().tolist())}")

        data[dataset] = {
            "adj": adj_sub,
            "feat": feat_sub,
            "label": label_sub,
        }

    all_labels = torch.cat(
        [data[d]["label"] for d in data],
        dim=0,
    ).cpu().numpy()

    num_classes = int(all_labels.max()) + 1

    cmap = plt.get_cmap("tab10", max(num_classes, 10))

    norm = mpl.colors.BoundaryNorm(
        boundaries=np.arange(-0.5, num_classes + 0.5, 1),
        ncolors=max(num_classes, 10),
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.4),
        constrained_layout=False,
    )

    plot_graph(
        axes[0, 0],
        data["cora"]["adj"],
        data["cora"]["label"],
        "(a) Cora synthetic graph",
        cmap,
        norm,
    )

    plot_graph(
        axes[0, 1],
        data["citeseer"]["adj"],
        data["citeseer"]["label"],
        "(b) Citeseer synthetic graph",
        cmap,
        norm,
    )

    plot_tsne(
        axes[1, 0],
        data["cora"]["feat"],
        data["cora"]["label"],
        "(c) Cora feature t-SNE",
        cmap,
        norm,
    )

    plot_tsne(
        axes[1, 1],
        data["citeseer"]["feat"],
        data["citeseer"]["label"],
        "(d) Citeseer feature t-SNE",
        cmap,
        norm,
    )

    handles = make_class_legend(all_labels, cmap, norm)

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=min(len(handles), 7),
        frameon=True,
        fancybox=False,
        edgecolor="0.75",
        handletextpad=0.35,
        columnspacing=0.8,
        borderpad=0.35,
    )

    plt.subplots_adjust(
        top=0.86,
        bottom=0.08,
        left=0.04,
        right=0.98,
        wspace=0.12,
        hspace=0.32,
    )

    out_png = OUT_DIR / "gsl_gcond_best_visualization_paper_style_less_nodes.png"
    out_pdf = OUT_DIR / "gsl_gcond_best_visualization_paper_style_less_nodes.pdf"

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")

    print(f"[SAVE FIGURE] {out_png}")
    print(f"[SAVE FIGURE] {out_pdf}")

    plt.show()


if __name__ == "__main__":
    main()