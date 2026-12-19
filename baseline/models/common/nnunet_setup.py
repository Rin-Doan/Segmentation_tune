"""nnU-Net v2 side of the baselines that run in nnU-Net (nnU-Net ResEnc L, MedNeXt L k3, Swin UNETR, TotalSegmentator
fine-tune): the environment, one raw dataset (train + val scans), the plans of each model, resumable preprocessing.

Raw dataset (Dataset701_VerSeOfficial in <out>/nnUNet/nnUNet_raw): the 141 train + 120 val scans of split.csv, the
prepared CT and ground truth with a RAS-aware affine (voxel (i, j, k) of the (I, P, L) array -> x = -0.7 k,
y = -0.7 j, z = -0.7 i) and "overwrite_image_reader_writer": "NibabelIOWithReorient", so nnU-Net hands the networks
the RAS order TotalSegmentator was trained on (the same set-up as Code/totalsegmentator_finetune: Dataset502).
Classes: 0 background, 1-24 C1 .. L5, 25 L6, 26 T13 (VerSe 28). splits_final.json: fold 0 = the official split
(train 141 / val 120); the test scans never enter nnU-Net's folders.

Plans (3d_fullres only):
  nnUNetResEncUNetLPlans   nnU-Net's ResEnc L preset (nnUNetPlannerResEncL, ~24 GB): the data's median spacing (0.7 mm)
  nnUNetPlans_1mm128       MedNeXt's and Swin UNETR's setting: 1.0 mm isotropic, patch 128^3, batch 2 (nnU-Net's
                           default planner with target spacing 1 mm; patch and batch set as in the MedNeXt paper)
  nnUNetPlans_TS           TotalSegmentator's own plans (Dataset292: 1.5 mm, patch 128^3, batch 2, its CT
                           normalisation), moved onto this dataset
"""
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import nibabel as nib
import numpy as np

from . import config as C

DATASET_ID = 701
DATASET_NAME = 'Dataset701_VerSeOfficial'
CONFIGURATION = '3d_fullres'
TRAINERS_DIR = os.path.join(C.HERE, 'trainers')
BYTES_CONVERT = 16          # peak RAM per 0.7 mm voxel while rewriting a scan (float32 + gzip)
BYTES_PREPROCESS = 40       # ... while nnU-Net preprocesses it (float64 copies, order-3 resampling)

PLANS = ('nnUNetResEncUNetLPlans', 'nnUNetPlans_1mm128', 'nnUNetPlans_TS')
MODELS = {
    'nnunet_resenc_l': dict(title='nnU-Net ResEnc L', trainer='nnUNetTrainerBaseline', plans='nnUNetResEncUNetLPlans'),
    'mednext_l_k3': dict(title='MedNeXt L (kernel 3)', trainer='nnUNetTrainerMedNeXtL3', plans='nnUNetPlans_1mm128'),
    'swin_unetr': dict(title='Swin UNETR', trainer='nnUNetTrainerSwinUNETR', plans='nnUNetPlans_1mm128'),
    'totalsegmentator_ft': dict(title='TotalSegmentator, fine-tuned', trainer='nnUNetTrainerTSFinetune',
                                plans='nnUNetPlans_TS', pretrained=True),
}


# ----------------------------------------------------------------------------------------------- environment
def root(paths):
    return os.path.join(paths['out'], 'nnUNet')


def set_env(paths, n_proc_da=None):
    """nnU-Net's folders under <out>/nnUNet (read lazily by nnunetv2.paths, so this works after importing nnunetv2
    too), the external trainers, no torch.compile unless nnUNet_compile is set (V100 cluster, checkpointed MedNeXt)."""
    r = root(paths)
    os.environ['nnUNet_raw'] = os.path.join(r, 'nnUNet_raw')
    os.environ['nnUNet_preprocessed'] = os.path.join(r, 'nnUNet_preprocessed')
    os.environ['nnUNet_results'] = os.path.join(r, 'nnUNet_results')
    os.environ['nnUNet_extTrainer'] = TRAINERS_DIR
    os.environ.setdefault('nnUNet_compile', 'f')
    if n_proc_da:
        os.environ['nnUNet_n_proc_DA'] = str(n_proc_da)
    for k in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        os.makedirs(os.environ[k], exist_ok=True)


def raw_dir():
    return os.path.join(os.environ['nnUNet_raw'], DATASET_NAME)


def preprocessed_dir():
    return os.path.join(os.environ['nnUNet_preprocessed'], DATASET_NAME)


def results_dir(model):
    m = MODELS[model]
    return os.path.join(os.environ['nnUNet_results'], DATASET_NAME, f'{m["trainer"]}__{m["plans"]}__{CONFIGURATION}')


def plans_file(plans):
    return os.path.join(preprocessed_dir(), plans + '.json')


def ready_marker(plans):
    return os.path.join(preprocessed_dir(), f'{plans}.{CONFIGURATION}.ready')


def ras_affine(s=C.SRC_SPACING):
    return np.array([[0, 0, -s, 0], [0, -s, 0, 0], [-s, 0, 0, 0], [0, 0, 0, 1]], np.float64)


# ----------------------------------------------------------------------------------------------- worker pool
def n_voxels(path):
    return int(np.prod(nib.load(path).shape[:3]))


def run_budgeted(fn, jobs, sizes, workers, budget, deadline, need_s=900):
    """fn(job) for every job in a spawn pool of `workers` processes, keeping the summed size (estimated bytes of
    RAM) of the running jobs below `budget` (a job larger than the budget runs alone). Largest first. Stops
    submitting when the deadline is near. -> (finished results, True when every job ran)."""
    order = sorted(range(len(jobs)), key=lambda i: -sizes[i])
    running, done, t0 = {}, [], time.time()
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=1) as pool:
        while order or running:
            submitted = False
            if not deadline.passed(need_s):
                for i in list(order):
                    used = sum(sizes[j] for j in running)
                    if len(running) < workers and (not running or used + sizes[i] <= budget):
                        running[i] = pool.apply_async(fn, (jobs[i],))
                        order.remove(i)
                        submitted = True
            elif not running:
                break
            for i, r in list(running.items()):
                if r.ready():
                    done.append(r.get())          # raises the worker's error, if any
                    del running[i]
                    print(f'  [{len(done)}/{len(jobs)}] {done[-1]} ({time.time() - t0:.0f} s)', flush=True)
            if not submitted:
                time.sleep(1.0)
    return done, len(done) == len(jobs)


def ram_budget(fraction=0.7):
    """Bytes for the worker pool: a fraction of the job's memory (SLURM_MEM_PER_NODE, MB) or of the free RAM."""
    mb = os.environ.get('SLURM_MEM_PER_NODE', '')
    if mb.isdigit():
        return int(fraction * int(mb) * 2 ** 20)
    import psutil
    return int(fraction * psutil.virtual_memory().available)


# ----------------------------------------------------------------------------------------------- raw dataset
def _save(arr, path):
    img = nib.Nifti1Image(arr, ras_affine())
    img.set_data_dtype(arr.dtype)
    img.header.set_slope_inter(1, 0)
    img.header.set_xyzt_units('mm')
    tmp = path[:-7] + f'.tmp{os.getpid()}.nii.gz'
    nib.save(img, tmp)
    os.replace(tmp, path)


def _convert_case(job):
    scan, ct_path, gt_path, out_img, out_seg = job
    if not os.path.exists(out_seg):
        gimg = nib.load(gt_path)
        gt = np.asarray(gimg.dataobj)
        gt = (np.rint(gt) if gt.dtype.kind == 'f' else gt).astype(np.int64)
        bad = set(np.unique(gt).tolist()) - set(C.CLASS_TO_VERSE.tolist())
        if bad:
            raise ValueError(f'{scan}: ground-truth labels {sorted(bad)} have no class')
        _save(C.VERSE_TO_CLASS[gt].astype(np.uint8), out_seg)
    if not os.path.exists(out_img):
        img = nib.load(ct_path)
        if not np.allclose(img.header.get_zooms()[:3], C.SRC_SPACING, atol=1e-3):
            raise ValueError(f'{scan}: spacing {img.header.get_zooms()[:3]}')
        _save(np.asarray(img.dataobj, dtype=np.float32), out_img)
    return scan


def dataset_json(n):
    return {'name': DATASET_NAME, 'description': 'VerSe 2019 + 2020, official train + val scans (training_original '
                                                 'split), prepared at 0.7 mm; baselines of Code/segmentation/baseline',
            'channel_names': {'0': 'CT'}, 'labels': {name: i for i, name in enumerate(C.CLASS_NAMES)},
            'numTraining': n, 'file_ending': '.nii.gz', 'overwrite_image_reader_writer': 'NibabelIOWithReorient'}


def build_raw(paths, workers, deadline):
    """imagesTr / labelsTr of the train + val scans (skips the ones already written). -> True when complete."""
    train, val = C.scans('train'), C.scans('val')
    d = raw_dir()
    os.makedirs(os.path.join(d, 'imagesTr'), exist_ok=True)
    os.makedirs(os.path.join(d, 'labelsTr'), exist_ok=True)
    jobs = []
    for s in train + val:
        ct, gt = C.find_volume(paths['verse']['image'], s), C.find_volume(paths['verse']['gt'], s)
        if ct is None or gt is None:
            raise FileNotFoundError(f'{s}: CT or ground truth missing in {paths["verse"]}')
        oi, og = os.path.join(d, 'imagesTr', f'{s}_0000.nii.gz'), os.path.join(d, 'labelsTr', f'{s}.nii.gz')
        if not (os.path.exists(oi) and os.path.exists(og)):
            jobs.append((s, ct, gt, oi, og))
    with open(os.path.join(d, 'dataset.json'), 'w') as f:
        json.dump(dataset_json(len(train) + len(val)), f, indent=2)
    print(f'raw dataset {d}: {len(train) + len(val) - len(jobs)} of {len(train) + len(val)} cases there, '
          f'{len(jobs)} to write ({workers} processes)', flush=True)
    if not jobs:
        return True
    sizes = [BYTES_CONVERT * n_voxels(j[1]) for j in jobs]
    _, complete = run_budgeted(_convert_case, jobs, sizes, workers, ram_budget(), deadline, need_s=600)
    return complete


# ----------------------------------------------------------------------------------------------- plans
def write_split():
    os.makedirs(preprocessed_dir(), exist_ok=True)
    split = [{'train': C.scans('train'), 'val': C.scans('val')}]
    with open(os.path.join(preprocessed_dir(), 'splits_final.json'), 'w') as f:
        json.dump(split, f, indent=1)
    shutil.copyfile(os.path.join(raw_dir(), 'dataset.json'), os.path.join(preprocessed_dir(), 'dataset.json'))


def fingerprint(workers):
    from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor
    f = os.path.join(preprocessed_dir(), 'dataset_fingerprint.json')
    if not os.path.exists(f):
        DatasetFingerprintExtractor(DATASET_ID, workers).run(overwrite_existing=False)
    return f


UNET_128 = {   # nnU-Net's PlainConvUNet for a 128^3 patch (the architecture of TotalSegmentator's plans); MedNeXt and
    # Swin UNETR build their own networks, this only keeps nnUNetPlans_1mm128 consistent for nnU-Net's default trainer
    'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
    'arch_kwargs': {'n_stages': 6, 'features_per_stage': [32, 64, 128, 256, 320, 320], 'conv_op': 'torch.nn.modules.conv.Conv3d',
                    'kernel_sizes': [[3, 3, 3]] * 6, 'strides': [[1, 1, 1]] + [[2, 2, 2]] * 5,
                    'n_conv_per_stage': [2] * 6, 'n_conv_per_stage_decoder': [2] * 5, 'conv_bias': True,
                    'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d', 'norm_op_kwargs': {'eps': 1e-05, 'affine': True},
                    'dropout_op': None, 'dropout_op_kwargs': None, 'nonlin': 'torch.nn.LeakyReLU',
                    'nonlin_kwargs': {'inplace': True}},
    '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin']}


def _only_fullres(plans):
    plans['configurations'] = {CONFIGURATION: plans['configurations'][CONFIGURATION]}
    return plans


def plan(ts_folder):
    """Writes the three plans files (each once)."""
    from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
    from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import \
        nnUNetPlannerResEncL
    if not os.path.exists(plans_file('nnUNetResEncUNetLPlans')):
        nnUNetPlannerResEncL(DATASET_ID).plan_experiment()
        p = _only_fullres(json.load(open(plans_file('nnUNetResEncUNetLPlans'))))
        json.dump(p, open(plans_file('nnUNetResEncUNetLPlans'), 'w'), indent=2)
    if not os.path.exists(plans_file('nnUNetPlans_1mm128')):
        ExperimentPlanner(DATASET_ID, plans_name='nnUNetPlans_1mm128',
                          overwrite_target_spacing=[1.0, 1.0, 1.0]).plan_experiment()
        p = _only_fullres(json.load(open(plans_file('nnUNetPlans_1mm128'))))
        c = p['configurations'][CONFIGURATION]
        c.update(spacing=[1.0, 1.0, 1.0], patch_size=[128, 128, 128], batch_size=2, architecture=UNET_128)
        json.dump(p, open(plans_file('nnUNetPlans_1mm128'), 'w'), indent=2)
    if not os.path.exists(plans_file('nnUNetPlans_TS')):
        p = _only_fullres(json.load(open(os.path.join(ts_folder, 'plans.json'))))
        p['dataset_name'] = DATASET_NAME
        p['plans_name'] = 'nnUNetPlans_TS'
        p['image_reader_writer'] = 'NibabelIOWithReorient'
        p['configurations'][CONFIGURATION]['data_identifier'] = f'nnUNetPlans_TS_{CONFIGURATION}'
        json.dump(p, open(plans_file('nnUNetPlans_TS'), 'w'), indent=2)
    for name in PLANS:
        p = json.load(open(plans_file(name)))
        c = p['configurations'][CONFIGURATION]
        print(f'{name}: spacing {c["spacing"]}, patch {c["patch_size"]}, batch {c["batch_size"]}, '
              f'data {c["data_identifier"]}', flush=True)


# ----------------------------------------------------------------------------------------------- preprocessing
def _preprocess_case(job):
    import nnunetv2  # noqa: F401  (spawned worker: environment set by the parent)
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    case, image, label, out, plans_path, dj = job
    pm = PlansManager(json.load(open(plans_path)))
    cm = pm.get_configuration(CONFIGURATION)
    pre = DefaultPreprocessor(verbose=False)
    pre.run_case_save(out, [image], label, pm, cm, dj)
    return case


def _case_done(out):
    if not (os.path.exists(out + '.pkl') and os.path.exists(out + '.b2nd') and os.path.exists(out + '_seg.b2nd')):
        return False
    try:
        import pickle
        with open(out + '.pkl', 'rb') as f:
            pickle.load(f)
        return True
    except Exception:
        return False


def preprocess(plans, workers, deadline):
    """nnU-Net's DefaultPreprocessor per case (run_case_save), skipping finished cases (nnU-Net's own preprocess
    deletes the folder first); writes the ready marker at the end. -> True when complete."""
    if os.path.exists(ready_marker(plans)):
        return True
    p = json.load(open(plans_file(plans)))
    out_dir = os.path.join(preprocessed_dir(), p['configurations'][CONFIGURATION]['data_identifier'])
    os.makedirs(out_dir, exist_ok=True)
    dj = json.load(open(os.path.join(preprocessed_dir(), 'dataset.json')))
    jobs = []
    for s in C.scans('train') + C.scans('val'):
        out = os.path.join(out_dir, s)
        if not _case_done(out):
            jobs.append((s, os.path.join(raw_dir(), 'imagesTr', f'{s}_0000.nii.gz'),
                         os.path.join(raw_dir(), 'labelsTr', f'{s}.nii.gz'), out, plans_file(plans), dj))
    print(f'preprocessing {plans}: {len(jobs)} cases to do ({workers} processes) -> {out_dir}', flush=True)
    if jobs:
        sizes = [BYTES_PREPROCESS * n_voxels(j[1]) for j in jobs]
        run_budgeted(_preprocess_case, jobs, sizes, workers, ram_budget(), deadline, need_s=1800)
    missing = [s for s in C.scans('train') + C.scans('val') if not _case_done(os.path.join(out_dir, s))]
    if missing:
        print(f'{plans}: {len(missing)} cases still missing ({missing[:3]})', flush=True)
        return False
    open(ready_marker(plans), 'w').write(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return True


def require_ready(plans):
    if not os.path.exists(ready_marker(plans)):
        print(f'{plans} is not preprocessed ({ready_marker(plans)} missing): run prepare_nnunet.py (prepare_nnunet.sh '
              f'on the cluster) first.', flush=True)
        sys.exit(C.EXIT_STOP)
