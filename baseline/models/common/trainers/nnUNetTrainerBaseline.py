"""nnUNetTrainer for the 1-day SLURM jobs of the cluster (the trainer of nnU-Net ResEnc L; base of the other
baselines' trainers). Training itself is nnU-Net's (data augmentation, loss, SGD 1e-2 poly, 1000 x 250 iterations);
only the job handling differs:
  - checkpoint_latest every SAVE_EVERY (5) epochs instead of 50 (a job that dies loses little),
  - stops cleanly before the job's deadline (environment BASELINE_DEADLINE, unix time, set by
    common/nnunet_train.py): saves checkpoint_latest and returns; the launcher exits 75 and training.sh queues the
    next job, which resumes from checkpoint_latest,
  - every new checkpoint_best and the checkpoint_final are also copied to $BASELINE_WEIGHTS_DIR (<out>/models_weight/<model>),
  - no torch.compile unless nnUNet_compile is set (V100s, MedNeXt's gradient checkpointing),
  - BASELINE_EPOCHS / BASELINE_ITERS (smoke tests only) shorten the training.
nnU-Net's final validation (perform_actual_validation) is not run by the launcher: the baselines are tested by
test.py on the test sets.
"""
import os
import sys
from time import time

import numpy as np
import torch
import torch.distributed as dist
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import empty_cache

SAVE_EVERY = 5
SAFETY_S = 300          # seconds kept free after the last epoch (saving the checkpoint, shutting down)


class nnUNetTrainerBaseline(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = SAVE_EVERY
        if os.environ.get('BASELINE_EPOCHS'):
            self.num_epochs = int(os.environ['BASELINE_EPOCHS'])
        if os.environ.get('BASELINE_ITERS'):
            self.num_iterations_per_epoch = int(os.environ['BASELINE_ITERS'])
            self.num_val_iterations_per_epoch = max(1, self.num_iterations_per_epoch // 5)
        self.stopped_for_time = False

    def _do_i_compile(self):
        if 'nnUNet_compile' not in os.environ:
            return False
        return super()._do_i_compile()

    def save_checkpoint(self, filename: str) -> None:
        """nnU-Net's checkpoint, written to a temporary file first: a job killed while saving leaves the previous
        checkpoint intact."""
        if self.local_rank != 0 or self.disable_checkpointing:
            return super().save_checkpoint(filename)
        tmp = filename + '.tmp'
        super().save_checkpoint(tmp)
        os.replace(tmp, filename)
        dest = os.environ.get('BASELINE_WEIGHTS_DIR')       # <out>/models_weight/<model>, set by nnunet_train.py
        name = os.path.basename(filename)
        if dest and name in ('checkpoint_best.pth', 'checkpoint_final.pth'):
            import shutil
            os.makedirs(dest, exist_ok=True)
            shutil.copyfile(filename, os.path.join(dest, name + '.tmp'))
            os.replace(os.path.join(dest, name + '.tmp'), os.path.join(dest, name))

    # ------------------------------------------------------------------------------------------- job time
    def _out_of_time(self) -> bool:
        deadline = float(os.environ.get('BASELINE_DEADLINE', 0) or 0)
        if deadline <= 0:
            return False
        epoch_s = (self.logger.get_value('epoch_end_timestamps', step=-1) -
                   self.logger.get_value('epoch_start_timestamps', step=-1))
        stop = time() + 1.3 * epoch_s + SAFETY_S > deadline
        if self.is_ddp:     # every rank must take the same decision
            t = torch.tensor([1.0 if stop else 0.0], device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            stop = bool(t.item() > 0)
        return stop

    def _stop_for_next_job(self):
        # on_epoch_end has advanced current_epoch already: save as on_train_end does
        self.current_epoch -= 1
        self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.pth'))
        self.current_epoch += 1
        old_stdout = sys.stdout
        with open(os.devnull, 'w') as f:
            sys.stdout = f
            for dl in (self.dataloader_train, self.dataloader_val):
                if dl is not None and isinstance(dl, (NonDetMultiThreadedAugmenter, MultiThreadedAugmenter)):
                    dl._finish()
            sys.stdout = old_stdout
        empty_cache(self.device)
        if self.is_ddp:
            dist.barrier()
        self.stopped_for_time = True
        self.print_to_log_file(f'Job time used up: stopped after epoch {self.current_epoch - 1}, checkpoint_latest '
                               f'saved; the next job resumes at epoch {self.current_epoch}.')

    def run_training(self):
        """nnUNetTrainer.run_training with a deadline check after every epoch."""
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()

            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)

            self.on_epoch_end()
            if self.current_epoch < self.num_epochs and self._out_of_time():
                self._stop_for_next_job()
                return
        self.on_train_end()


def unwrap(network):
    """The plain module of a (DDP and / or torch.compile) wrapped network."""
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    mod = network.module if isinstance(network, DDP) else network
    return mod._orig_mod if isinstance(mod, OptimizedModule) else mod


def poly_adamw(trainer, eps=1e-4):
    """AdamW (MedNeXt's / Swin UNETR's optimiser in the MedNeXt code base: eps 1e-4 for fp16) + nnU-Net's poly decay."""
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
    opt = torch.optim.AdamW(trainer.network.parameters(), trainer.initial_lr, weight_decay=trainer.weight_decay, eps=eps)
    return opt, PolyLRScheduler(opt, trainer.initial_lr, trainer.num_epochs)


def ds_weights(n):
    w = np.array([1 / (2 ** i) for i in range(n)])
    return w / w.sum()
