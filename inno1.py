# -*- coding: utf-8 -*-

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
from training_utils import EarlyStopping, LearningRateScheduler, MixedPrecisionTrainer, clip_gradients, TrainingMonitor

try:
    from visualization import TensorBoardLogger, plot_training_curves
    VISUALIZATION_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Visualization features not available: {e}")
    VISUALIZATION_AVAILABLE = False

    class TensorBoardLogger:
        def __init__(self, *args, **kwargs):
            self.enabled = False

        def start_run(self, *args, **kwargs):
            return None

        def log_scalar(self, *args, **kwargs):
            pass

        def log_scalars(self, *args, **kwargs):
            pass

        def close(self):
            pass

    def plot_training_curves(*args, **kwargs):
        print("Warning: plot_training_curves not available. Install matplotlib to enable.")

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
    # Initialize TensorBoard logger
    if VISUALIZATION_AVAILABLE:
        tb_logger = TensorBoardLogger(log_dir='runs', experiment_name=f'M3Dphormer_{args.dataset}')
    else:
        tb_logger = TensorBoardLogger()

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

        # original training indices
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

        model.reset_parameters()
        optimizer = torch.optim.Adam(
            [{"params": model.parameters()}],
            weight_decay=args.wd,
            lr=args.lr
        )

        # training helpers
        early_stopping = EarlyStopping(
            patience=getattr(args, 'early_stopping_patience', 50),
            min_delta=getattr(args, 'early_stopping_min_delta', 0.0),
            mode='max',
            restore_best=True
        ) if getattr(args, 'use_early_stopping', False) else None

        lr_scheduler = LearningRateScheduler(
            optimizer,
            scheduler_type=getattr(args, 'lr_scheduler', 'cosine'),
            T_max=args.epochs,
            eta_min=1e-6
        ) if getattr(args, 'use_lr_scheduler', False) else None

        amp_trainer = MixedPrecisionTrainer(
            enabled=getattr(args, 'use_amp', False)
        )

        training_monitor = TrainingMonitor()

        # start TensorBoard run
        tb_logger.start_run(run_id=run)
        tb_logger.log_scalar(f'Run{run}/LabelRate', actual_rate, 0)

        best_val_ori = float('-inf')
        best_test_ori = float('-inf')

        for epoch in range(1, args.epochs + 1):

            model.train()
            optimizer.zero_grad()

            edge_mask = dataset.graph['edge_masks']

            # mixed precision training
            with amp_trainer.autocast_context():
                out = model(dataset.graph['all_feat'], edge_mask)
                out = F.log_softmax(out, dim=-1)

                # supervised loss only on subsampled train_idx
                loss1, loss2 = model.cls_loss(
                    out, dataset.label, dataset.label_global, train_idx, criterion
                )
                total_loss = loss1 + loss2

            # backward
            scaled_loss = amp_trainer.scale_loss(total_loss)
            scaled_loss.backward()

            # gradient clipping
            grad_clip = getattr(args, 'grad_clip', 0.0)
            if grad_clip > 0:
                grad_norm = clip_gradients(
                    model,
                    max_norm=grad_clip,
                    use_amp=amp_trainer.enabled,
                    scaler=amp_trainer.scaler
                )
                if epoch % args.display_step == 0:
                    tb_logger.log_scalar(f'Run{run}/GradientNorm', grad_norm, epoch)

            # optimizer step
            amp_trainer.step(optimizer)

            # evaluation on full splits
            result = evaluate(
                model, dataset, split_idx, eval_func, criterion, args, edge_mask=edge_mask
            )

            # learning rate scheduling
            if lr_scheduler is not None:
                if lr_scheduler.scheduler_type == 'plateau':
                    lr_scheduler.step(result[1].item())
                else:
                    lr_scheduler.step()
                current_lr = lr_scheduler.get_lr()
            else:
                current_lr = args.lr

            logger.add_result(run, result[:-1])

            # update training monitor
            training_monitor.update(
                train_loss=result[3].item(),
                train_acc=result[0].item(),
                val_loss=result[4].item(),
                val_acc=result[1].item(),
                test_loss=result[5].item(),
                test_acc=result[2].item(),
                lr=current_lr
            )

            # TensorBoard metrics
            tb_logger.log_scalars(f'Run{run}/Metrics', {
                'Train/Loss': result[3].item(),
                'Train/Acc': result[0].item(),
                'Val/Loss': result[4].item(),
                'Val/Acc': result[1].item(),
                'Test/Loss': result[5].item(),
                'Test/Acc': result[2].item(),
            }, epoch)
            tb_logger.log_scalar(f'Run{run}/LearningRate', current_lr, epoch)

            # early stopping
            if early_stopping is not None:
                if early_stopping(result[1].item(), model, epoch):
                    logger.write(f'Early stopping at epoch {epoch}')
                    logger.write(
                        f'Best validation acc: {100 * early_stopping.best_score:.2f}% '
                        f'at epoch {early_stopping.best_epoch}'
                    )
                    break

            if result[1] > best_val_ori:
                best_val_ori = result[1]
                best_test_ori = result[2]
                if args.save_model:
                    save_model(
                        args, model, optimizer, run, epoch=epoch,
                        scheduler=lr_scheduler.scheduler if lr_scheduler else None,
                        best_val_acc=best_val_ori, best_test_acc=best_test_ori
                    )

            if epoch % args.display_step == 0:
                logger.write(
                    f'Epoch: {epoch:02d}, '
                    f'Train Loss: {result[3]:.4f}, Train Acc: {100 * result[0]:.2f}%, '
                    f'Valid Loss: {result[4]:.4f}, Valid Acc: {100 * result[1]:.2f}%, '
                    f'Test Loss: {result[5]:.4f}, Test Acc: {100 * result[2]:.2f}%, '
                    f'Best Valid: {100 * best_val_ori:.2f}%, '
                    f'Best Test: {100 * best_test_ori:.2f}%, '
                    f'LR: {current_lr:.6f}'
                )

        # save training curves
        if getattr(args, 'save_training_curves', False) and VISUALIZATION_AVAILABLE:
            try:
                curve_path = f'training_curves/run_{run}_{args.dataset}_labelrate_{args.label_rate}.png'
                os.makedirs('training_curves', exist_ok=True)
                plot_training_curves(training_monitor.history, save_path=curve_path)
                logger.write(f'Training curves saved to {curve_path}')
            except Exception as e:
                logger.write(f'Warning: Failed to save training curves: {e}')

        logger.print_statistics(run)

    tb_logger.close()
    results = logger.print_statistics()
    return results


# argument parsing
parser = argparse.ArgumentParser(description='M3Dphormer Training with Label-Efficiency Setting')
parser_add_main_args(parser)
parser.add_argument(
    '--label_rate',
    type=float,
    default=1.0,
    help='Fraction of labeled training nodes used for supervised loss (0,1].'
)
args = parser.parse_args()

# device
### set device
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
if args.dataset in ('questions',):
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