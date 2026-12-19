"""TotalSegmentator (Wasserthal et al., Radiology: AI 2023, https://arxiv.org/abs/2208.05868; code
https://github.com/wasserth/TotalSegmentator) fine-tuned on the VerSe train scans: nnU-Net's fine-tuning (the
nnUNetTrainer recipe, SGD 1e-2 poly, 1000 x 250 iterations) started from TotalSegmentator's vertebrae model
(Dataset292, its plans nnUNetPlans_TS: 1.5 mm, patch 128^3, batch 2) without mirroring, as TotalSegmentator was
trained (nnUNetTrainerNoMirroring). All weights come from Dataset292; the output layers are mapped class by class
(C1 .. L5 from TotalSegmentator's rows; L6 starts as L5, T13 as T12; its S1 / sacrum rows are dropped: VerSe
labels neither)."""
import numpy as np
import torch

try:
    from .nnUNetTrainerBaseline import nnUNetTrainerBaseline, unwrap
except ImportError:         # imported as a top-level module by nnU-Net's nnUNet_extTrainer search
    from nnUNetTrainerBaseline import nnUNetTrainerBaseline, unwrap

# our classes (0 background, 1-24 C1 .. L5, 25 L6, 26 T13) <- TotalSegmentator's rows (0 background, 1 sacrum, 2 S1,
# 3 L5, .., 7 L1, 8 T12, .., 19 T1, 20 C7, .., 26 C1)
TS_ROW = np.array([0] + [27 - c for c in range(1, 25)] + [3, 8])


class nnUNetTrainerTSFinetune(nnUNetTrainerBaseline):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def load_totalsegmentator(self, checkpoint_path: str):
        """All weights of TotalSegmentator's checkpoint; the 1x1x1 output layers (decoder.seg_layers.*) row by row."""
        if not self.was_initialized:
            self.initialize()
        src = torch.load(checkpoint_path, map_location='cpu', weights_only=False)['network_weights']
        net = unwrap(self.network)
        dst = net.state_dict()
        rows = torch.as_tensor(TS_ROW)
        new = {}
        for k, v in dst.items():
            if k not in src:
                raise KeyError(f'{k} not in TotalSegmentator\'s weights')
            w = src[k]
            if '.seg_layers.' in k:
                if w.shape[0] != 27 or v.shape[0] != len(TS_ROW):
                    raise ValueError(f'{k}: {tuple(w.shape)} -> {tuple(v.shape)}')
                w = w[rows]
            if w.shape != v.shape:
                raise ValueError(f'{k}: TotalSegmentator {tuple(w.shape)} vs network {tuple(v.shape)}')
            new[k] = w.to(v.dtype)
        net.load_state_dict(new)
        self.print_to_log_file(f'TotalSegmentator weights loaded from {checkpoint_path} ({len(new)} tensors; output '
                               f'rows mapped: L6 <- L5, T13 <- T12)')
