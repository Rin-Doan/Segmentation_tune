"""wandb logging for training.py (experiment2 four_colour), as in classification/*/wandb_logger.py.

A logging problem (no wandb installed, no network, no login) never stops a multi-hour run: it only prints
"wandb disabled". The wandb run id is kept in <run dir>/wandb_id.txt, so a resumed training and a later evaluation
continue the same wandb run. WANDB_MODE=offline / disabled work as usual.
"""
import math
from pathlib import Path

try:
    import wandb
except ImportError:             # e.g. on the cluster without wandb
    wandb = None

_ON = False


def wandb_init(config: dict, name: str, run_dir, fresh: bool = False,
               architecture: str = "nnU-Net v2 PlainConvUNet on the component mask, 4 colours (cyclic-shift loss)") -> None:
    """fresh: a new training starts in run_dir, so an old wandb id there is not continued."""
    global _ON
    try:
        if wandb is None:
            raise ImportError("wandb is not installed")
        id_file = Path(run_dir) / "wandb_id.txt"
        if fresh:
            id_file.unlink(missing_ok=True)
        run_id = (id_file.read_text().strip() or None) if id_file.exists() else None
        run = wandb.init(
            project="segmentation",
            name=name,
            id=run_id,
            resume="allow" if run_id else None,
            config={"architecture": architecture, "task": "vertebra separation (4 colours)", "experiment": "experiment2",
                    **config},
        )
        if run is not None:
            id_file.write_text(run.id)
        _ON = True
    except Exception as e:  # noqa: BLE001
        print(f"wandb disabled: {e!r}", flush=True)
        _ON = False


def _numbers(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items()
            if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))}


def wandb_log(metrics: dict) -> None:
    """One row per epoch; NaN (validation only every VAL_EVERY epochs) is left out."""
    if not _ON:
        return
    try:
        wandb.log(_numbers(metrics))
    except Exception as e:  # noqa: BLE001
        print(f"wandb log failed: {e!r}", flush=True)


def wandb_summary(metrics: dict) -> None:
    """Final evaluation numbers -> the run's summary."""
    if not _ON:
        return
    try:
        wandb.run.summary.update(_numbers(metrics))
    except Exception as e:  # noqa: BLE001
        print(f"wandb summary failed: {e!r}", flush=True)


def wandb_finish() -> None:
    if _ON:
        try:
            wandb.finish()
        except Exception as e:  # noqa: BLE001
            print(f"wandb finish failed: {e!r}", flush=True)
