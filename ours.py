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


def run_semi(args):
    global n, deg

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

        full_train_idx = split_idx['train'].to(device)
        num_full = full_train_idx.size(0)

        if not (0.0 < args.label_rate <= 1.0):
            raise ValueError(f"label_rate must be in (0, 1], got {args.label_rate}")

        num_labeled = max(1, int(num_full * args.label_rate))

        if num_labeled < num_full:
            if args.label_select == 'random':
                perm = torch.randperm(num_full, device=device)
                chosen = perm[:num_labeled]
                train_idx = full_train_idx[chosen]
            elif args.label_select == 'degree':
                full_degrees = deg[full_train_idx]
                sorted_idx = torch.argsort(full_degrees, descending=True)
                chosen = sorted_idx[:num_labeled]
                train_idx = full_train_idx[chosen]
            else:
                raise ValueError(f"Unknown label_select strategy: {args.label_select}")
        else:
            train_idx = full_train_idx

        actual_rate = float(train_idx.size(0)) / float(num_full) if num_full > 0 else 0.0
        logger.write(
            f"Run {run}: label_rate={args.label_rate:.3f}, "
            f"label_select={args.label_select}, "
            f"labeled_nodes={train_idx.size(0)}/{num_full}"
        )

        # unlabeled mask on original nodes [0..n-1]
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

            # 1) supervised loss on labeled nodes
            out = model(dataset.graph['all_feat'], edge_mask)
            out = F.log_softmax(out, dim=-1)

            loss1, loss2 = model.cls_loss(
                out, dataset.label, dataset.label_global, train_idx, criterion
            )
            sup_loss = loss1 + loss2

            total_loss = sup_loss

            # 2) consistency regularization on unlabeled nodes
            if args.use_consistency and unlabeled_mask.any():
                all_feat_aug = F.dropout(
                    dataset.graph['all_feat'],
                    p=args.feat_drop,
                    training=True
                )

                out_aug = model(all_feat_aug, edge_mask)
                out_aug = F.log_softmax(out_aug, dim=-1)

                p_orig = out[:n].exp()
                p_aug = out_aug[:n].exp()

                p_orig_u = p_orig[unlabeled_mask]
                p_aug_u = p_aug[unlabeled_mask]

                if p_orig_u.numel() > 0:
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

    results = logger.print_statistics()
    return results


parser = argparse.ArgumentParser(
    description='M3Dphormer Training (Label Rate + Consistency + Label Selection)'
)
parser_add_main_args(parser)
parser.add_argument(
    '--label_rate',
    type=float,
    default=1.0,
    help='Fraction of labeled training nodes used for supervised loss (0,1].'
)
parser.add_argument(
    '--label_select',
    type=str,
    default='random',
    choices=['random', 'degree'],
    help='Strategy for selecting labeled nodes under label_rate.'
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

if args.cpu or not torch.cuda.is_available():
    device = torch.device("cpu")
else:
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

data_dir = osp.join(osp.expanduser('~'), 'datasets/')
dataset = load_dataset(data_dir, args.dataset)

if len(dataset.label.shape) == 1:
    dataset.label = dataset.label.unsqueeze(-1)
dataset.label = dataset.label.to(device)

if args.split in ["random"]:
    split_idx_lst = load_splits(data_dir, name=args.dataset)
else:
    split_idx_lst = [dataset.split]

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

deg = torch.bincount(dataset.graph['edge_index'][0], minlength=n).to(device)

augment_graph(args, dataset)
if args.split == "fixed":
    dataset.graph["all_feat"] = torch.cat(
        [dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0
    )

if args.dataset in ('questions'):
    criterion = nn.BCEWithLogitsLoss()
else:
    criterion = nn.NLLLoss()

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
logger.write("total parameters: ", total_params, " total trainable parameters: ", total_params)

results = run_semi(args)

if args.save_result:
    save_result(args, results)
os._exit(1)