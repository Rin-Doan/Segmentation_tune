"""MedNeXt-L, kernel 3 (Roy et al., MICCAI 2023, https://arxiv.org/abs/2303.09975; code
https://github.com/MIC-DKFZ/MedNeXt) in nnU-Net v2, as the official nnU-Net v1 trainer nnUNetTrainerV2_MedNeXt_L_kernel3:
MedNeXt(n_channels 32, exp_r [3,4,8,8,8,8,8,4,3], block_counts [3,4,8,8,8,8,8,4,3], kernel 3, do_res, do_res_up_down,
outside-block gradient checkpointing), deep supervision on all 5 outputs (weights 1, 1/2, .. 1/16, normalised: the v1
trainer's net_num_pool_op_kernel_sizes trick), AdamW lr 1e-3 (weight decay 3e-5, eps 1e-4), poly decay, 1000 epochs x
250 iterations, plans nnUNetPlans_1mm128 (1.0 mm, patch 128^3, batch 2). Architecture: mednextv1/ (vendored)."""
import torch
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

try:
    from .mednextv1 import MedNeXt
    from .nnUNetTrainerBaseline import nnUNetTrainerBaseline, unwrap, poly_adamw, ds_weights
except ImportError:         # imported as a top-level module by nnU-Net's nnUNet_extTrainer search
    from mednextv1 import MedNeXt
    from nnUNetTrainerBaseline import nnUNetTrainerBaseline, unwrap, poly_adamw, ds_weights

N_DS = 5    # MedNeXt's outputs: full resolution, 1/2, 1/4, 1/8, 1/16


class nnUNetTrainerMedNeXtL3(nnUNetTrainerBaseline):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True):
        # the deep-supervision heads always exist (checkpoints load strictly); do_ds switches their outputs
        net = MedNeXt(in_channels=num_input_channels, n_channels=32, n_classes=num_output_channels,
                      exp_r=[3, 4, 8, 8, 8, 8, 8, 4, 3], kernel_size=3, deep_supervision=True, do_res=True,
                      do_res_up_down=True, block_counts=[3, 4, 8, 8, 8, 8, 8, 4, 3], checkpoint_style='outside_block')
        net.do_ds = enable_deep_supervision
        return net

    def set_deep_supervision_enabled(self, enabled: bool):
        unwrap(self.network).do_ds = enabled

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        return [[1 / 2 ** i] * 3 for i in range(N_DS)]

    def _build_loss(self):
        loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False,
                               'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                              ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
        if self.enable_deep_supervision:
            loss = DeepSupervisionWrapper(loss, ds_weights(N_DS))
        return loss

    def configure_optimizers(self):
        return poly_adamw(self, eps=1e-4)
