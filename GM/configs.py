'''Configuration for different datasets'''

def load_config(args):
    dataset = args.dataset
    
    # -----------------------------
    # 数据集超参数
    # -----------------------------
    if dataset in ['flickr']:
        args.nlayers = 2
        args.hidden = 256
        args.weight_decay = 5e-3
        args.dropout = 0.0

    if dataset in ['reddit']:
        args.nlayers = 2
        args.hidden = 256
        args.weight_decay = 0e-4
        args.dropout = 0

    if dataset in ['ogbn-arxiv']:
        args.hidden = 256
        args.weight_decay = 0
        args.dropout = 0

    # -----------------------------
    # GSL 参数（Graph Structure Learning）
    # -----------------------------
    if not hasattr(args, 'use_gsl'):
        args.use_gsl = False          # 是否启用 GSL

    if not hasattr(args, 'gsl_k'):
        args.gsl_k = 3                # Top-k 边数量

    if not hasattr(args, 'gsl_alpha'):
        args.gsl_alpha = 0.3          # 融合权重 alpha

    if not hasattr(args, 'gsl_tau'):
        args.gsl_tau = 0.0            # prune 阈值

    if not hasattr(args, 'gsl_mode'):
        args.gsl_mode = 'add'         # 可选 add / prune / add_prune

    return args