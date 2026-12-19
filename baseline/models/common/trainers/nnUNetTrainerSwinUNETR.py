"""Swin UNETR (Hatamizadeh et al., BrainLes 2021 / MICCAI workshop, https://arxiv.org/abs/2201.01266; Tang et al.,
CVPR 2022, https://arxiv.org/abs/2111.14791; code https://github.com/Project-MONAI/research-contributions/tree/main/
SwinUNETR) in nnU-Net v2, as the Swin UNETR baseline of the MedNeXt code base (nnUNetTrainerV2_SwinUNETR_128x128x128,
nnU-Net framework as in nnU-Net Revisited): MONAI SwinUNETR(feature_size 48, no gradient checkpointing), no deep
supervision, AdamW lr 1e-4 (weight decay 3e-5, eps 1e-4), poly decay, 1000 epochs x 250 iterations, plans
nnUNetPlans_1mm128 (1.0 mm, patch 128^3, batch 2). From scratch, as in nnU-Net Revisited (all methods trained from
scratch, SwinUNETR integrated into the nnU-Net framework): the public self-supervised weights are not used, since
the other trained baselines have no outside pre-training either."""
import torch
from monai.networks.nets import SwinUNETR

try:
    from .nnUNetTrainerBaseline import nnUNetTrainerBaseline, poly_adamw
except ImportError:         # imported as a top-level module by nnU-Net's nnUNet_extTrainer search
    from nnUNetTrainerBaseline import nnUNetTrainerBaseline, poly_adamw


class nnUNetTrainerSwinUNETR(nnUNetTrainerBaseline):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = False
        self.initial_lr = 1e-4

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = False):
        return SwinUNETR(in_channels=num_input_channels, out_channels=num_output_channels, feature_size=48,
                         use_checkpoint=False, spatial_dims=3)

    def set_deep_supervision_enabled(self, enabled: bool):
        pass

    def configure_optimizers(self):
        return poly_adamw(self, eps=1e-4)
