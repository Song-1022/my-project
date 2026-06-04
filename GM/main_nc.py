import sys
import os
import json

ROOT_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn

from utils.utils_graph import *
from utils.utils import *


def load_gsl_function():
    """
    Load GSL function from GM/structure_learning.py.

    Supported function names:
    1. apply_gsl
    2. enhance_adj
    3. apply_feature_gsl
    """
    try:
        from structure_learning import apply_gsl
        return apply_gsl
    except Exception:
        pass

    try:
        from structure_learning import enhance_adj
        return enhance_adj
    except Exception:
        pass

    try:
        from structure_learning import apply_feature_gsl
        return apply_feature_gsl
    except Exception:
        pass

    try:
        from GM.structure_learning import apply_gsl
        return apply_gsl
    except Exception:
        pass

    try:
        from GM.structure_learning import enhance_adj
        return enhance_adj
    except Exception:
        pass

    try:
        from GM.structure_learning import apply_feature_gsl
        return apply_feature_gsl
    except Exception:
        pass

    raise ImportError(
        "Cannot find a GSL function in structure_learning.py. "
        "Please define one of: apply_gsl, enhance_adj, apply_feature_gsl."
    )


def to_scipy_csr(adj):
    """
    Convert adjacency matrix to scipy csr_matrix.
    GCond / DataGraph / Transd2Ind generally expect scipy sparse adjacency.
    """
    import scipy.sparse as sp

    if sp.issparse(adj):
        return adj.tocsr()

    if torch.is_tensor(adj):
        adj = adj.detach().cpu().numpy()

    adj = np.asarray(adj)
    return sp.csr_matrix(adj)


def edge_sum(adj):
    """
    Safely calculate edge-weight sum for scipy / torch / numpy adjacency.
    """
    if torch.is_tensor(adj):
        return float(adj.detach().cpu().sum().item())

    return float(adj.sum())


def call_gsl_function(gsl_func, adj, features, args, labels=None):
    """
    Call GSL function with compatibility.

    New structure_learning.py supports:
        min_sim
        max_add_ratio
        labels
        label_consistent

    Old structure_learning.py may not support them.
    This wrapper first tries the new arguments, then falls back to old arguments.
    """
    try:
        return gsl_func(
            adj=adj,
            features=features,
            k=args.gsl_k,
            alpha=args.gsl_alpha,
            tau=args.gsl_tau,
            mode=args.gsl_mode,
            min_sim=args.gsl_min_sim,
            max_add_ratio=args.gsl_max_add_ratio,
            labels=labels,
            label_consistent=args.gsl_label_consistent,
        )
    except TypeError:
        return gsl_func(
            adj=adj,
            features=features,
            k=args.gsl_k,
            alpha=args.gsl_alpha,
            tau=args.gsl_tau,
            mode=args.gsl_mode,
        )


def apply_gsl_to_data(data, data_full, args):
    """
    Apply graph structure learning after data loading and before GCond training.

    改动点：
    1. 保存原始图结构，用于最终测试；
    2. 默认只增强 train-train 子图，避免直接修改 val/test 结构；
    3. 支持 min_sim 和 max_add_ratio，限制新增边数量。
    """
    gsl_func = load_gsl_function()

    print("[GSL] Applying graph structure learning...")
    print(
        f"[GSL] mode={args.gsl_mode}, "
        f"k={args.gsl_k}, "
        f"alpha={args.gsl_alpha}, "
        f"tau={args.gsl_tau}, "
        f"min_sim={args.gsl_min_sim}, "
        f"max_add_ratio={args.gsl_max_add_ratio}"
    )

    # 保存原始图结构，后面 agent_transduct.py 测试时可以使用
    if hasattr(data_full, "adj"):
        data.adj_full_eval = data_full.adj.copy()

    if hasattr(data, "adj_train"):
        data.adj_train_eval = data.adj_train.copy()

    if hasattr(data, "adj_val"):
        data.adj_val_eval = data.adj_val.copy()

    if hasattr(data, "adj_test"):
        data.adj_test_eval = data.adj_test.copy()

    print(f"[GSL] Before edges in full graph: {edge_sum(data_full.adj)}")

    # 优先只增强训练节点子图，避免直接改 val/test 结构
    if hasattr(data, "idx_train"):
        idx_train = np.array(data.idx_train)

        adj_train_raw = data_full.adj[np.ix_(idx_train, idx_train)]
        features_train = data_full.features[idx_train]

        labels_train = None

        if getattr(args, "gsl_label_consistent", False):
            if hasattr(data, "labels_train"):
                labels_train = data.labels_train
            elif hasattr(data, "labels_full"):
                labels_train = data.labels_full[idx_train]
            elif hasattr(data_full, "labels"):
                labels_train = data_full.labels[idx_train]
            elif hasattr(data, "labels"):
                labels_train = data.labels[idx_train]

            if labels_train is None:
                print("[GSL Warning] Cannot find train labels. Label-consistent GSL disabled.")
            else:
                print("[GSL] Train labels found for label-consistent GSL.")

        print(f"[GSL] Before edges in train graph: {edge_sum(adj_train_raw)}")

        adj_train_gsl = call_gsl_function(
            gsl_func=gsl_func,
            adj=adj_train_raw,
            features=features_train,
            args=args,
            labels=labels_train,
        )

        adj_train_gsl = to_scipy_csr(adj_train_gsl)

        print(f"[GSL] After edges in train graph: {edge_sum(adj_train_gsl)}")

        # 只把 train-train 子图替换成 GSL 后的结构
        adj_full_gsl = data_full.adj.copy().tolil()
        adj_full_gsl[np.ix_(idx_train, idx_train)] = adj_train_gsl
        adj_full_gsl = adj_full_gsl.tocsr()

        data_full.adj = adj_full_gsl

        if hasattr(data, "adj_full"):
            data.adj_full = adj_full_gsl

        data.adj_train = adj_train_gsl

        # val/test 子图保持原始图
        if hasattr(data, "idx_val"):
            data.adj_val = data.adj_full_eval[np.ix_(data.idx_val, data.idx_val)]

        if hasattr(data, "idx_test"):
            data.adj_test = data.adj_full_eval[np.ix_(data.idx_test, data.idx_test)]

        print(f"[GSL] After edges in full graph for training: {edge_sum(data_full.adj)}")

    else:
        # 兜底：如果没有 idx_train，才对全图做 GSL
        adj_gsl = call_gsl_function(
            gsl_func=gsl_func,
            adj=data_full.adj,
            features=data_full.features,
            args=args,
        )

        data_full.adj = to_scipy_csr(adj_gsl)

        if hasattr(data, "adj_full"):
            data.adj_full = data_full.adj

        print(f"[GSL] After edges in full graph: {edge_sum(data_full.adj)}")

    print("[GSL] Graph structure learning finished.")

    return data, data_full


def main():
    parser = argparse.ArgumentParser(description="Parameters for GCBM-node classification")

    parser.add_argument("--config", type=str, default="config.json", help="Path to the config JSON file")
    parser.add_argument("--config_dir", type=str, default="configs")
    parser.add_argument("--section", type=str, default="")
    parser.add_argument("--wandb", type=int, default=1, help="Use wandb")
    parser.add_argument("--wandb_id", type=str, default="", help="wandb ID")
    parser.add_argument("--method", type=str, default="GCond", help="Method")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU id")
    parser.add_argument("--dataset", type=str, default="cora", help="Dataset")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--save_dir", type=str, default="save", help="Save directory")
    parser.add_argument("--keep_ratio", type=float, default=1.0)
    parser.add_argument("--reduction_rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=15, help="Random seed")
    parser.add_argument("--alpha", type=float, default=0, help="Regularization term")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--save", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=600, help="Number of epochs")
    parser.add_argument("--nlayers", type=int, default=2, help="Number of layers")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden layer size")
    parser.add_argument("--lr_adj", type=float, default=0.01)
    parser.add_argument("--lr_feat", type=float, default=1e-4)
    parser.add_argument("--lr_model", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--normalize_features", type=bool, default=True)
    parser.add_argument("--sgc", type=int, default=1)
    parser.add_argument("--gt", type=int, default=0)
    parser.add_argument("--inner", type=int, default=0)
    parser.add_argument("--outer", type=int, default=20)
    parser.add_argument("--transductive", type=int, default=1)
    parser.add_argument("--one_step", type=int, default=0)

    # inductive setting
    parser.add_argument("--option", type=int, default=0)
    parser.add_argument("--label_rate", type=float, default=1)

    # CTRL
    parser.add_argument("--init_way", type=str, default="Random")
    parser.add_argument("--dis_metric", type=str, default="ours", help="Distance metric")
    parser.add_argument("--beta", type=float, default=0.5, help="coefficient for euclidean distance")

    # EXGC
    parser.add_argument("--early_stopping", type=int, default=0)
    parser.add_argument("--max_epochs_without_improvement", type=int, default=200)
    parser.add_argument("--prune", type=float, default=0.05)
    parser.add_argument("--mining", type=float, default=0.001)
    parser.add_argument("--circulation", type=int, default=20)

    # SGDD
    parser.add_argument("--mx_size", type=int, default=100)
    parser.add_argument(
        "--ep_ratio",
        type=float,
        default=0.5,
        help="control the ratio of direct edges predict term in the graph.",
    )
    parser.add_argument(
        "--sinkhorn_iter",
        type=int,
        default=10,
        help="use sinkhorn iteration to warm-up the transport plan.",
    )
    parser.add_argument("--opt_scale", type=float, default=0, help="control the scale of the opt loss")

    # coreset init
    parser.add_argument(
        "--coreset_method",
        type=str,
        default="kcenter",
        choices=["kcenter", "herding", "random"],
    )

    # ============================================================
    # GSL-GCond parameters
    # ============================================================
    parser.add_argument(
        "--use_gsl",
        action="store_true",
        help="whether to use graph structure learning before GCond",
    )
    parser.add_argument(
        "--gsl_k",
        type=int,
        default=3,
        help="top-k neighbors for graph structure learning",
    )
    parser.add_argument(
        "--gsl_alpha",
        type=float,
        default=0.3,
        help="fusion weight alpha for graph structure learning",
    )
    parser.add_argument(
        "--gsl_tau",
        type=float,
        default=0.0,
        help="threshold tau for pruning low-similarity edges",
    )
    parser.add_argument(
        "--gsl_mode",
        type=str,
        default="add",
        choices=["add", "prune", "add_prune"],
        help="GSL mode: add, prune, or add_prune",
    )
    parser.add_argument(
        "--gsl_min_sim",
        type=float,
        default=0.1,
        help="minimum similarity threshold for adding GSL edges",
    )
    parser.add_argument(
        "--gsl_max_add_ratio",
        type=float,
        default=0.2,
        help="maximum ratio of added edges compared with original edges",
    )
    parser.add_argument(
        "--gsl_label_consistent",
        action="store_true",
        help="only add GSL edges between training nodes with the same label",
    )

    args = parser.parse_args()

    # Save GSL command-line values to avoid being overwritten by config/load_config.
    gsl_keys = {
        "use_gsl",
        "gsl_k",
        "gsl_alpha",
        "gsl_tau",
        "gsl_mode",
        "gsl_min_sim",
        "gsl_max_add_ratio",
        "gsl_label_consistent",
    }
    gsl_cli_values = {key: getattr(args, key) for key in gsl_keys}

    # 读取 config.json
    config_path = os.path.join(args.config_dir, args.config)

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)

        section_config = {}

        if args.section in config:
            section_config = config[args.section]

        for key, value in section_config.items():
            # Do not let config overwrite GSL command-line switches.
            if key not in gsl_keys:
                setattr(args, key, value)

    # 读取 GM/configs.py 里的数据集默认配置
    try:
        from configs import load_config
        args = load_config(args)
    except Exception as e:
        print(f"[Warning] load_config skipped: {e}")

    # Restore GSL command-line values after load_config.
    for key, value in gsl_cli_values.items():
        setattr(args, key, value)

    torch.cuda.set_device(args.gpu_id)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    print(args)

    if getattr(args, "use_gsl", False):
        print(
            f"[GSL PARAM CHECK] mode={args.gsl_mode}, "
            f"k={args.gsl_k}, "
            f"alpha={args.gsl_alpha}, "
            f"tau={args.gsl_tau}, "
            f"min_sim={args.gsl_min_sim}, "
            f"max_add_ratio={args.gsl_max_add_ratio}, "
            f"label_consistent={args.gsl_label_consistent}"
        )

    if not os.path.exists(args.data_dir):
        os.makedirs(args.data_dir)

    if not os.path.exists(f"{args.save_dir}/{args.method}"):
        os.makedirs(f"{args.save_dir}/{args.method}")

    if getattr(args, "use_gsl", False):
        gsl_save_dir = os.path.join(args.save_dir, "GSL_GCond")
        if not os.path.exists(gsl_save_dir):
            os.makedirs(gsl_save_dir)

    data_pyg = [
        "cora",
        "citeseer",
        "pubmed",
        "cornell",
        "texas",
        "wisconsin",
        "chameleon",
        "squirrel",
    ]

    if args.dataset in data_pyg:
        data_full = get_dataset(args.dataset, args.normalize_features, args.data_dir)
        data = Transd2Ind(data_full, keep_ratio=args.keep_ratio)
    else:
        if args.transductive:
            data = DataGraph(args.dataset, data_dir=args.data_dir)
        else:
            data = DataGraph(args.dataset, label_rate=args.label_rate, data_dir=args.data_dir)

        data_full = data.data_full

    # ============================================================
    # Apply GSL after data loading and before GCond
    # ============================================================
    if getattr(args, "use_gsl", False):
        data, data_full = apply_gsl_to_data(data, data_full, args)

    if data_full.adj.shape[0] < args.mx_size:
        args.mx_size = data_full.adj.shape[0]
    elif args.transductive:
        data.adj_mx = data_full.adj[: args.mx_size, : args.mx_size]
    else:
        while True:
            subgraph_nodes = np.random.choice(
                data_full.adj.shape[0],
                args.mx_size,
                replace=False,
            )
            subgraph = data_full.adj[np.ix_(subgraph_nodes, subgraph_nodes)]

            if subgraph.sum() > 0:
                break

        data.adj_mx = subgraph

    if args.transductive:
        from agent_transduct import GCond
    else:
        from agent_induct import GCond

    # ============================================================
    # DEBUG:
    # Confirm which GCond file is actually loaded.
    # If this path is not GM/agent_transduct.py when --transductive 1,
    # then you are editing a different file from the one being executed.
    # ============================================================
    import inspect
    print("[DEBUG] GCond loaded from:", inspect.getfile(GCond))

    agent = GCond(data, args, device="cuda")
    agent.train()


if __name__ == "__main__":
    main()