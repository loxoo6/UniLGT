from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops

from logger import *
from data import load_dataset
from utils import eval_acc, eval_rocauc, load_splits, augment_graph, modify_globalMask
from evaluate import *
from parse import parse_model, parser_add_main_args
import os.path as osp
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def fix_seed(seed=110):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def visualize_tsne(dataset, model, train_idx, args, run_id, n, save_dir="vis_tsne"):
    
    model.eval()
    edge_mask = dataset.graph["edge_masks"]

    
    with torch.no_grad():
        out = model(dataset.graph["all_feat"], edge_mask)  # [tot_nodes, C]

    
    node_repr = out[:n].detach().cpu().numpy()            

   
    y = dataset.label[:n].squeeze(-1).detach().cpu().numpy()
    num_classes = int(y.max() + 1)

    
    train_idx_cpu = train_idx.detach().cpu()
    mask_L = torch.zeros(n, dtype=torch.bool)
    mask_L[train_idx_cpu] = True
    mask_L = mask_L.numpy()

   
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        random_state=0,
        init="pca",
    )
    z = tsne.fit_transform(node_repr)   # [n, 2]

    
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(6, 5))

   
    plt.scatter(
        z[~mask_L, 0],
        z[~mask_L, 1],
        s=5,
        c="lightgray",
        alpha=0.4,
        label="Unlabeled",
    )

    for c in range(num_classes):
        idx = (y == c) & mask_L
        if idx.sum() == 0:
            continue
        plt.scatter(
            z[idx, 0],
            z[idx, 1],
            s=20,
            alpha=0.9,
            label=f"Class {c} (labeled)",
        )

    plt.axis("off")
    plt.title(f"{args.dataset}, label_rate={args.label_rate:.2f}, run={run_id}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    plt.tight_layout()

    fname = f"tsne_{args.dataset}_rho{args.label_rate:.2f}_run{run_id}.pdf"
    plt.savefig(os.path.join(save_dir, fname), dpi=300)
    plt.close()

def run_semi(args):
    global n  # number of original nodes

    for run in range(args.runs):

        fix_seed(args.seed + run)

        if args.split in ["random"]:
            split_idx = split_idx_lst[run]
            modify_globalMask(args, dataset, split_idx, run)
            dataset.graph["all_feat"] = torch.cat(
                [dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0
            )
        else:
            split_idx = split_idx_lst[0]

        # full training indices
        full_train_idx = split_idx['train'].to(device)

        # subsample labeled nodes according to label_rate
        if not (0.0 < args.label_rate <= 1.0):
            raise ValueError(f"label_rate must be in (0, 1], got {args.label_rate}")

        num_full = full_train_idx.size(0)
        num_labeled = max(1, int(num_full * args.label_rate))

        if num_labeled < num_full:
            perm = torch.randperm(num_full, device=device)
            train_idx = full_train_idx[perm[:num_labeled]]
        else:
            train_idx = full_train_idx

        actual_rate = float(train_idx.size(0)) / float(num_full) if num_full > 0 else 0.0
        logger.write(
            f"Run {run}: label_rate target={args.label_rate:.3f}, "
            f"actual={actual_rate:.3f}, labeled_nodes={train_idx.size(0)}/{num_full}"
        )

        # unlabeled mask over original nodes [0..n-1]
        unlabeled_mask = torch.ones(n, dtype=torch.bool, device=device)
        unlabeled_mask[train_idx] = False

        model.reset_parameters()
        optimizer = torch.optim.Adam(
            [{"params": model.parameters()}],
            weight_decay=args.wd,
            lr=args.lr
        )

        best_val_ori = float('-inf')
        best_test_ori = float('-inf')

        for epoch in range(1, args.epochs + 1):

            model.train()
            optimizer.zero_grad()

            edge_mask = dataset.graph['edge_masks']

            # 1) forward on original features
            out = model(dataset.graph['all_feat'], edge_mask)
            out = F.log_softmax(out, dim=-1)

            loss1, loss2 = model.cls_loss(
                out, dataset.label, dataset.label_global, train_idx, criterion
            )
            sup_loss = loss1 + loss2

            total_loss = sup_loss

            # 2) optional consistency regularization on unlabeled nodes
            if args.use_consistency and unlabeled_mask.any():
                # feature-level dropout to get an augmented view
                all_feat_aug = F.dropout(
                    dataset.graph['all_feat'],
                    p=args.feat_drop,
                    training=True
                )

                out_aug = model(all_feat_aug, edge_mask)
                out_aug = F.log_softmax(out_aug, dim=-1)

                # probabilities for original nodes only (exclude global tokens)
                p_orig = out[:n].exp()
                p_aug = out_aug[:n].exp()

                p_orig_u = p_orig[unlabeled_mask]
                p_aug_u = p_aug[unlabeled_mask]

                if p_orig_u.numel() > 0:
                    # MSE consistency loss on probabilities
                    cons_loss = torch.mean((p_orig_u - p_aug_u) ** 2)
                    total_loss = total_loss + args.consistency_lambda * cons_loss
                else:
                    cons_loss = torch.tensor(0.0, device=device)
            else:
                cons_loss = torch.tensor(0.0, device=device)

            total_loss.backward()
            optimizer.step()

            result = evaluate(
                model, dataset, split_idx, eval_func, criterion, args, edge_mask=edge_mask
            )

            logger.add_result(run, result[:-1])

            if result[1] > best_val_ori:
                best_val_ori = result[1]
                best_test_ori = result[2]
                if args.save_model:
                    save_model(args, model, optimizer, run)

            if epoch % args.display_step == 0:
                logger.write(
                    f'Epoch: {epoch:02d}, '
                    f'Train Loss: {result[3]:.4f}, Train Acc: {100 * result[0]:.2f}%, '
                    f'Valid Loss: {result[4]:.4f}, Valid Acc: {100 * result[1]:.2f}%, '
                    f'Test Loss: {result[5]:.4f}, Test Acc: {100 * result[2]:.2f}%, '
                    f'Best Valid: {100 * best_val_ori:.2f}%, '
                    f'Best Test: {100 * best_test_ori:.2f}%, '
                    f'SupLoss: {sup_loss.item():.4f}, ConsLoss: {cons_loss.item():.4f}'
                )

        logger.print_statistics(run)

        
        visualize_tsne(dataset, model, train_idx, args, run_id=run, n=n)

    results = logger.print_statistics()
    return results


# argument parsing
parser = argparse.ArgumentParser(description='Training Pipeline for Node Classification (Label Efficiency + Consistency)')
parser_add_main_args(parser)
parser.add_argument(
    '--label_rate',
    type=float,
    default=1.0,
    help='Fraction of labeled training nodes used for supervised loss (0,1].'
)
parser.add_argument(
    '--use_consistency',
    action='store_true',
    help='Enable consistency regularization on unlabeled nodes.'
)
parser.add_argument(
    '--consistency_lambda',
    type=float,
    default=1.0,
    help='Weight of the consistency loss term.'
)
parser.add_argument(
    '--feat_drop',
    type=float,
    default=0.3,
    help='Feature dropout rate used for consistency regularization.'
)
args = parser.parse_args()

# device
if args.cpu or not torch.cuda.is_available():
    device = torch.device("cpu")
else:
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

# data loading
data_dir = osp.join(osp.expanduser('~'), 'datasets/')
dataset = load_dataset(data_dir, args.dataset)

if len(dataset.label.shape) == 1:
    dataset.label = dataset.label.unsqueeze(-1)
dataset.label = dataset.label.to(device)

if args.split in ["random"]:
    split_idx_lst = load_splits(data_dir, name=args.dataset)
else:
    split_idx_lst = [dataset.split]

# basic dataset info
n = dataset.graph['num_nodes']
e = dataset.graph['edge_index'].shape[1]
c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
d = dataset.graph['node_feat'].shape[1]

dataset.graph['edge_index'] = to_undirected(dataset.graph['edge_index'])
dataset.graph['edge_index'], _ = remove_self_loops(dataset.graph['edge_index'])
dataset.graph['edge_index'], _ = add_self_loops(dataset.graph['edge_index'], num_nodes=n)

dataset.graph['edge_index'], dataset.graph['node_feat'] = \
    dataset.graph['edge_index'].to(device), dataset.graph['node_feat'].to(device)
num_edges = dataset.graph['edge_index'].shape[1]

augment_graph(args, dataset)
if args.split == "fixed":
    dataset.graph["all_feat"] = torch.cat(
        [dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0
    )

# loss function
if args.dataset in ('questions'):
    criterion = nn.BCEWithLogitsLoss()
else:
    criterion = nn.NLLLoss()

# eval metric
if args.metric == 'rocauc':
    eval_func = eval_rocauc
else:
    eval_func = eval_acc

logger = Logger(args.runs, args)
logger.write(
    f"dataset {args.dataset} | num nodes {n} | num edge {e} | "
    f"num node feats {d} | num classes {c}"
)
logger.write(args)
model = parse_model(args, n, c, d, dataset.label_global.shape[0], device)
logger.write('MODEL:', model)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
logger.write("total parameters: ", total_params, " total trainable parameters: ", trainable_params)

# training
results = run_semi(args)

# save results
if args.save_result:
    save_result(args, results)
os._exit(1)