import os
import pickle as pkl
import random
import warnings

import numpy as np
import torch
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


DATA_DIR = "data"
CONDENSED_DIR = "save/GCond"
FIG_DIR = "figs"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATASETS = {
    "cora": {
        "raw_name": "cora",
        "condensed_adj": "adj_cora_1.0_15.pt",
    },
    "citeseer": {
        "raw_name": "citeseer",
        "condensed_adj": "adj_citeseer_1.0_15.pt",
    },
}

VIS_NODE_NUM = 36
ORIGINAL_TOP_K = 2
SYN_TOP_K = 2
DPI = 600

NODE_SIZE = 260
EDGE_WIDTH = 2.0
EDGE_ALPHA = 0.65

PALETTE = [
    "#F6C445",
    "#8BC34A",
    "#38B6C9",
    "#F28E2B",
    "#4E79A7",
    "#E15759",
]


def load_pickle(path):
    with open(path, "rb") as f:
        try:
            return pkl.load(f, encoding="latin1")
        except TypeError:
            return pkl.load(f)


def load_planetoid_graph(dataset_name):
    graph_path = os.path.join(
        DATA_DIR,
        dataset_name,
        "raw",
        f"ind.{dataset_name}.graph"
    )

    if not os.path.exists(graph_path):
        raise FileNotFoundError(f"找不到原始图文件：{graph_path}")

    graph_dict = load_pickle(graph_path)

    max_node = 0
    for node, neighbors in graph_dict.items():
        max_node = max(max_node, int(node))
        if len(neighbors) > 0:
            max_node = max(max_node, max(map(int, neighbors)))

    G = nx.Graph()
    G.add_nodes_from(range(max_node + 1))

    for node, neighbors in graph_dict.items():
        node = int(node)
        for nb in neighbors:
            nb = int(nb)
            if node != nb:
                G.add_edge(node, nb)

    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def load_condensed_adj(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到凝缩图文件：{path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adj = torch.load(path, map_location="cpu")

    if torch.is_tensor(adj):
        if adj.is_sparse:
            adj = adj.to_dense()
        adj = adj.detach().cpu().float().numpy()
    else:
        adj = np.asarray(adj, dtype=np.float32)

    adj = (adj + adj.T) / 2.0
    np.fill_diagonal(adj, 0.0)
    return adj


def keep_topk_edges_unweighted(G, top_k=2):
    H = nx.Graph()
    H.add_nodes_from(G.nodes())

    degrees = dict(G.degree())

    for u in G.nodes():
        neighbors = list(G.neighbors(u))
        neighbors = sorted(neighbors, key=lambda x: degrees.get(x, 0), reverse=True)

        for v in neighbors[:top_k]:
            if u != v:
                H.add_edge(u, v)

    return H


def sample_original_subgraph(G, n=36):
    degrees = dict(G.degree())
    start = max(degrees, key=degrees.get)

    sampled = []
    visited = {start}
    queue = [start]

    while queue and len(sampled) < n:
        cur = queue.pop(0)
        sampled.append(cur)

        neighbors = list(G.neighbors(cur))
        neighbors = sorted(neighbors, key=lambda x: degrees.get(x, 0), reverse=True)

        for nb in neighbors:
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)

            if len(sampled) + len(queue) >= n * 2:
                break

    if len(sampled) < n:
        remaining = list(set(G.nodes()) - set(sampled))
        sampled.extend(random.sample(remaining, n - len(sampled)))

    G_sub = G.subgraph(sampled[:n]).copy()
    mapping = {old: i for i, old in enumerate(G_sub.nodes())}
    G_sub = nx.relabel_nodes(G_sub, mapping, copy=True)

    return keep_topk_edges_unweighted(G_sub, top_k=ORIGINAL_TOP_K)


def build_clean_synthetic_graph(adj, n=36, top_k=2):
    weighted_degree = adj.sum(axis=1)
    selected = np.argsort(weighted_degree)[-n:]
    selected = sorted(selected.tolist())

    sub_adj = adj[np.ix_(selected, selected)]

    G = nx.Graph()
    G.add_nodes_from(range(len(selected)))

    edge_weight = {}

    for i in range(sub_adj.shape[0]):
        row = sub_adj[i].copy()
        row[i] = 0.0

        if row.max() <= 0:
            continue

        top_idx = np.argsort(row)[-top_k:]

        for j in top_idx:
            if i == j:
                continue

            w = float(sub_adj[i, j])
            if w <= 0:
                continue

            a, b = sorted((i, int(j)))
            edge_weight[(a, b)] = max(edge_weight.get((a, b), 0), w)

    for (u, v), w in edge_weight.items():
        G.add_edge(u, v, weight=w)

    return G


def community_colors(G):
    if G.number_of_edges() == 0:
        return [PALETTE[0] for _ in G.nodes()]

    try:
        communities = list(nx.community.greedy_modularity_communities(G))
    except Exception:
        communities = [set(G.nodes())]

    node_color = {}
    for i, com in enumerate(communities):
        color = PALETTE[i % len(PALETTE)]
        for node in com:
            node_color[node] = color

    return [node_color.get(node, PALETTE[0]) for node in G.nodes()]


def draw_clean_graph(ax, G, title, bottom_label):
    pos = nx.spring_layout(
        G,
        seed=SEED,
        k=0.95,
        iterations=500
    )

    node_colors = community_colors(G)

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color="#5f5f5f",
        width=EDGE_WIDTH,
        alpha=EDGE_ALPHA
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=NODE_SIZE,
        edgecolors="white",
        linewidths=1.5
    )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=10)

    ax.text(
        0.5,
        -0.08,
        bottom_label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold"
    )

    ax.axis("off")


def visualize_dataset(dataset_key, cfg):
    raw_name = cfg["raw_name"]
    condensed_adj_path = os.path.join(CONDENSED_DIR, cfg["condensed_adj"])

    print(f"[INFO] Processing {dataset_key.upper()}")

    G_full = load_planetoid_graph(raw_name)
    adj_syn = load_condensed_adj(condensed_adj_path)

    G_original = sample_original_subgraph(G_full, n=VIS_NODE_NUM)
    G_syn = build_clean_synthetic_graph(adj_syn, n=VIS_NODE_NUM, top_k=SYN_TOP_K)

    os.makedirs(FIG_DIR, exist_ok=True)

    save_path = os.path.join(
        FIG_DIR,
        f"{dataset_key}_paper_style_30_40_nodes.png"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    draw_clean_graph(
        axes[0],
        G_original,
        title="Original Graph",
        bottom_label="G"
    )

    draw_clean_graph(
        axes[1],
        G_syn,
        title="Condensed Graph",
        bottom_label="G′"
    )

    arrow = FancyArrowPatch(
        (0.47, 0.50),
        (0.53, 0.50),
        transform=fig.transFigure,
        arrowstyle="simple",
        mutation_scale=35,
        fc="#B0BEC5",
        ec="#B0BEC5",
        alpha=0.9
    )
    fig.patches.append(arrow)

    fig.suptitle(
        f"{dataset_key.upper()} Graph Condensation Visualization",
        fontsize=18,
        fontweight="bold",
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved: {save_path}")
    print(f"[INFO] Original visual graph: nodes={G_original.number_of_nodes()}, edges={G_original.number_of_edges()}")
    print(f"[INFO] Condensed visual graph: nodes={G_syn.number_of_nodes()}, edges={G_syn.number_of_edges()}")


if __name__ == "__main__":
    for dataset_key, cfg in DATASETS.items():
        visualize_dataset(dataset_key, cfg)

    print("[INFO] Done.")