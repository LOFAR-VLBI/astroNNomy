import os
import re
import torch
from pathlib import Path
from functools import partial, lru_cache
from torchvision.transforms import v2
from torchvision.transforms.functional import InterpolationMode
import numpy as np
from torch.nn.functional import interpolate
import torcheval.metrics.functional as tef
import random
import wandb
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
import matplotlib.pyplot as plt


class Rotate90Transform:
    def __init__(self, angles=[0, 90, 180, 270]):
        self.angles = angles

    def __call__(self, x):
        angle = np.random.choice(self.angles)
        return v2.functional.rotate(x, int(angle), InterpolationMode.BILINEAR)

    def __repr__(self):
        attrs = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"


class RotateAndCrop:
    def __init__(self, rotate=True):
        self.rotate = rotate
        self.max_crop_factor = np.sqrt(2)

    def __call__(self, x):
        angle = 0
        if self.rotate:
            angle = np.random.uniform(-180, 180)
            x = v2.functional.rotate(x, angle, InterpolationMode.BILINEAR)

        angle_rad = np.deg2rad(angle)
        *_, h, w = x.shape
        # Compute the factor with which the image needs to be cropped to perfectly fit the largest possible square
        min_crop_factor = abs(np.cos(angle_rad)) + abs(np.sin(angle_rad))
        crop_size = int(
            min(h, w) / np.random.uniform(min_crop_factor, self.max_crop_factor)
        )

        return v2.functional.center_crop(x, crop_size)

    def __repr__(self):
        attrs = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"


class ResizeAndNoise:
    def __init__(self, resize=0, noise_sigma=0.0):
        self.resize = resize
        self.noise_sigma = noise_sigma

    def __call__(self, x):
        return resize_and_noise(x, self.resize, self.noise_sigma)

    def __repr__(self):
        attrs = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"


class RandomResizeAndNoise:
    def __init__(self, resize_min=0, resize_max=0, noise_sigma=0.0):
        self.sizes = list(range(resize_min, resize_max + 1, 56))
        self.noise_sigma = noise_sigma

    def __call__(self, x):
        size = np.random.choice(self.sizes)
        return resize_and_noise(x, size, self.noise_sigma)

    def __repr__(self):
        attrs = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"
    
def resize_and_noise(x, size, noise_sigma=0.0):
    """
    Resample to `size`, then optionally add Gaussian noise.

    antialias=True is the low-pass prefilter that keeps decimation from aliasing high-frequency
    power into the image (torch's equivalent of skimage's anti_aliasing_sigma=(s-1)/2); it is a
    no-op when upsampling. noise_sigma is an absolute SNR-jitter augmentation, applied after the
    resample so its magnitude is the one the network actually sees.
    """
    *_, h, w = x.shape
    if size != h or size != w:
        if x.dtype in (torch.float32, torch.float64):
            x = interpolate(
                x, size=(size, size), mode="bilinear", antialias=True, align_corners=False
            )
        else:
            # bilinear+antialias is not implemented for the reduced-precision types
            x = interpolate(
                x.to(torch.float32),
                size=(size, size),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            ).to(x.dtype)

    if noise_sigma:
        # generate in float32: torch has no vectorized normal kernel for bfloat16/float16
        noise = torch.randn(x.shape, device=x.device, dtype=torch.float32).to(x.dtype)
        x = x + noise * noise_sigma

    return x


def get_logging_dir(logging_root: str, /, **kwargs):
    # As version string, prefer $SLURM_ARRAY_JOB_ID, then $SLURM_JOB_ID, then 0.
    version = int(os.getenv("SLURM_ARRAY_JOB_ID", os.getenv("SLURM_JOB_ID", 0)))
    version_appendix = int(os.getenv("SLURM_ARRAY_TASK_ID", 0))
    while True:
        version_dir = "__".join(
            (
                f"version_{version}_{version_appendix}",
                *(f"{k}_{v}" for k, v in kwargs.items()),
            )
        )

        logging_dir = Path(logging_root) / version_dir

        if not logging_dir.exists():
            break
        version_appendix += 1

    return str(logging_dir.resolve())


def merge_metrics(suffix, **kwargs):
    return {f"{k}/{suffix}": v for k, v in kwargs.items()}


def wb_write_metrics(metrics: dict, global_step: int):
    for metric_name, value in metrics.items():
        if "pr_curve" in metric_name and isinstance(value, tuple):
            preds, targets = value
            fig, ax = plt.subplots()
            PrecisionRecallDisplay.from_predictions(
                targets.cpu(),
                preds.cpu(),
                ax=ax,
                name="stop",
            )
            # Log the matplotlib figure as a WandB image
            metrics[metric_name] = wandb.Image(fig)
            plt.close(fig)  # Close the figure to avoid memory leaks

        elif "confusion_matrix" in metric_name and isinstance(value, tuple):
            probs, targets = value
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(
                targets.cpu(),
                (probs >= 0.5).to(probs.dtype).cpu(),
                # labels= keeps it 2x2 even when a split holds only one class
                labels=[0, 1],
                display_labels=["continue", "stop"],
                cmap="Blues",
                colorbar=False,
                ax=ax,
            )
            metrics[metric_name] = wandb.Image(fig)
            plt.close(fig)

    wandb.log(metrics, step=global_step)


def _wandb_config(config):
    """
    Config as plain python: main() puts the mean/std tensors in data_transforms, and wandb's
    config serializer should not be handed torch tensors.
    """
    return {
        section: {
            key: value.tolist() if isinstance(value, torch.Tensor) else value
            for key, value in values.items()
        }
        for section, values in vars(config).items()
    }


def setup_wandb(config, model, logging_dir, log_freq):
    wandb.login()
    # version_<jobid>_<taskid>__<model kwargs>, the versioning get_logging_dir already does
    run_name = Path(logging_dir).name
    wandb.init(
        config=_wandb_config(config),
        name=run_name,
        # version_<jobid>: keeps one slurm array sweep together
        group=run_name.split("__")[0].rsplit("_", 1)[0],
        **config.logging["wandb"],
    )
    wandb.watch(model, log="gradients", log_freq=log_freq)


def log_checkpoint(checkpoint_path):
    """
    Upload a checkpoint as a wandb artifact. Named after the run id, since run names contain
    characters that artifact names don't allow.
    """
    wandb.log_model(
        path=checkpoint_path, name=f"ckpt-{wandb.run.id}", aliases=["best"]
    )


@torch.no_grad()
def log_metrics(
    loss,
    logits,
    targets,
    log_suffix,
    global_step,
    write_metrics_f,
    **kwargs,
):
    # 1 -  preds since 'stop' (0) is the positive class
    targets = 1 - targets
    probs = 1 - torch.sigmoid(logits)
    ap = tef.binary_auprc(probs, targets)

    metrics = merge_metrics(
        bce_loss=loss,
        au_pr_curve=ap,
        **(
            {
                "pr_curve": (probs.to(torch.float32), targets.to(torch.float32)),
                "confusion_matrix": (
                    probs.to(torch.float32),
                    targets.to(torch.float32),
                ),
            }
            if "training" not in log_suffix
            else {}
        ),
        suffix=log_suffix,
        **kwargs,
    )

    write_metrics_f(metrics=metrics, global_step=global_step)


def label_smoother(
    labels: torch.tensor, smoothing_factor: float = 0.1, stochastic: bool = True
):
    smoothing_factor = smoothing_factor - (
        torch.rand_like(labels) * smoothing_factor * stochastic
    )
    smoothed_label = (1 - smoothing_factor) * labels + 0.5 * smoothing_factor
    return smoothed_label


@lru_cache(maxsize=2)
def get_transforms(
    transform_group: str = "C1",
    crop: bool = False,
    resize_min: int = 0,
    resize_max: int = 0,
    resize_val: int = 560,
    mean: float = 0,
    std: float = 1,
    noise_sigma: float = 0.0,
    val: bool = False,
    **kwargs,
):

    if val:
        resize_min = resize_val if resize_val else resize_max
        resize_max = resize_val if resize_val else resize_max

    assert (
        resize_min <= resize_max
    ), "resize_min must be smaller or equal than resize_max"

    transform_group = "C1" if val else transform_group
    crop = True if "O" in transform_group else crop

    transforms = [v2.Normalize(mean=mean, std=std)]

    if transform_group == "D4":
        transforms.append(Rotate90Transform())
    elif transform_group == "O2" or crop:
        transforms.append(RotateAndCrop(rotate=transform_group == "O2"))

    if resize_min and resize_max:
        transforms.append(RandomResizeAndNoise(resize_min, resize_max, noise_sigma))

    if transform_group != "C1" and not val:
        transforms.append(v2.RandomHorizontalFlip(p=0.5))
    return v2.Compose(transforms)


def get_augment_transforms(
    transform_group: str = "C1",
    crop: bool = False,
    resize_min: int = 0,
    resize_max: int = 0,
    resize_val: int = 560,
    mean: float = 0,
    std: float = 1,
    noise_sigma: float = 0.0,
    **kwargs,
):
    """
    A transform per augmentation variant, to measure how much the model's predictions and
    features move when the input is transformed. Returns (variants, val_transform).
    """

    transforms = {}
    val_transforms = get_transforms(
        transform_group=transform_group,
        crop=crop,
        resize_val=resize_val,
        resize_min=resize_min,
        resize_max=resize_max,
        mean=mean,
        std=std,
        noise_sigma=noise_sigma,
        val=True,
    )

    for group, crop_aug in [
        ("C1", False),
        ("C1", True),
        ("D4", False),
        ("D4", True),
        ("O2", True),
    ]:

        transforms[f"group={group}, crop={crop_aug}"] = get_transforms(
            transform_group=group,
            crop=crop_aug,
            resize_min=resize_val,
            resize_max=resize_val,
            mean=mean,
            std=std,
            noise_sigma=noise_sigma,
            val=False,
        )

    for resize in range(224, 1344 + 1, 224):
        transforms[f"resize={resize}"] = get_transforms(
            transform_group="C1",
            crop=crop,
            resize_min=resize,
            resize_max=resize,
            mean=mean,
            std=std,
            noise_sigma=noise_sigma,
            val=False,
        )

    return transforms, val_transforms


def set_seed(seed):
    os.environ["TRAIN_SEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def get_optimizer(parameters: list[torch.Tensor], lr: float, **kwargs):
    return torch.optim.AdamW(parameters, lr=lr, **kwargs)


def migrate_legacy_keys(state_dict):
    """
    Checkpoints written before the finetuned_state_dict fix name the transformer blocks
    'blocks0.' instead of 'blocks.0.', so every LoRA tensor in them silently failed to load.
    The weights themselves are fine; only the names need repairing.
    """
    return {
        re.sub(r"\.blocks(\d+)\.", r".blocks.\1.", key): value
        for key, value in state_dict.items()
    }


def load_checkpoint(ckpt_path, device="cuda"):
    if os.path.isfile(ckpt_path):
        ckpt_dict = torch.load(ckpt_path, weights_only=False, map_location=device)
    else:
        files = os.listdir(ckpt_path)
        possible_checkpoints = list(filter(lambda x: x.endswith(".pth"), files))
        if len(possible_checkpoints) == 0:
            raise ValueError(
                f"No checkpoint file found in the given checkpoint directory: {ckpt_path}"
            )
        elif len(possible_checkpoints) != 1:
            raise ValueError(
                f"Too many checkpoint files in the given checkpoint directory. Please specify the model you want to load directly."
            )
        ckpt_path = f"{ckpt_path}/{possible_checkpoints[0]}"
        ckpt_dict = torch.load(ckpt_path, weights_only=False, map_location=device)

    config = ckpt_dict["config"]

    model = ckpt_dict["model"](
        **config.model,
        dinov3_weights=vars(config).get("dinov3", {}).get("weights"),
    ).to(device)

    # strict=False is intended: a checkpoint holds only the finetuned subset, so the frozen
    # backbone's keys are legitimately missing. An *unexpected* key never is - it means a saved
    # tensor landed nowhere, which is how the LoRA weights went missing unnoticed.
    state_dict = migrate_legacy_keys(ckpt_dict["model_state_dict"])
    result = model.load_state_dict(state_dict, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            f"{len(result.unexpected_keys)} key(s) in '{ckpt_path}' matched nothing in the "
            f"model, e.g. {result.unexpected_keys[:3]}. The checkpoint and the model disagree."
        )

    optim = ckpt_dict.get("optimizer", torch.optim.AdamW)(
        params=[param for param in model.parameters() if param.requires_grad],
        **config.optimizer,
    )
    optim.load_state_dict(ckpt_dict["optimizer_state_dict"])

    return {"model": model, "optim": optim, "config": config}


def save_checkpoint(logging_dir, model, optimizer, global_step, config, **kwargs):
    os.makedirs(logging_dir, exist_ok=True)
    old_checkpoints = Path(logging_dir).glob("*.pth")
    for old_checkpoint in old_checkpoints:
        Path.unlink(old_checkpoint)

    checkpoint_path = logging_dir + f"/ckpt_step={global_step}.pth"

    torch.save(
        {
            "model": type(model),
            "model_state_dict": model.finetuned_state_dict(),
            "optimizer": type(optimizer),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": global_step,
            "config": config,
            **kwargs,
        },
        f=checkpoint_path,
    )

    return checkpoint_path


if __name__ == "__main__":

    thing = RandomResizeAndNoise(534, 899)
    print(thing)
