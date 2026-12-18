"""Configuration objects for CaMo-JEPA training."""

from dataclasses import dataclass, field
from typing import Tuple
import os

_RUN_DIR = os.environ.get("RUN_DIR", "work_dirs")


def _motion_pos_env() -> bool | None:
    value = os.environ.get("MOTION_POS")
    if value is None:
        return None
    if value.lower() not in {"true", "false", "1", "0"}:
        raise ValueError("MOTION_POS must be true, false, 1 or 0")
    return value.lower() in {"true", "1"}


@dataclass(frozen=True)
class CaMoJEPAConfig:
    dataset_root: str = os.environ.get("DATASET_ROOT", "/dataset/camo_jepa/datasets_converted_interp")
    dataset_split: str = "train"
    history_length: int = 16
    stride: int = 1
    image_size: Tuple[int, int] = (256, 256)
    max_cached_episodes: int = 16
    # Per GPU under torchrun.
    batch_size: int = field(default_factory=lambda: int(os.environ.get("BATCH_SIZE", 12)))
    seed: int = field(default_factory=lambda: int(os.environ.get("SEED", 17)))
    shuffle: bool = True
    num_workers: int = 4


    # Trainable model components
    freeze_context_encoder: bool = True
    freeze_target_encoder: bool = True
    freeze_flow_estimator: bool = True
    freeze_motion_encoder: bool = False
    freeze_fusion: bool = False
    freeze_factorizer: bool = False
    freeze_confounder: bool = False
    freeze_predictor: bool = False

    # Ablation study flags (Read from ENV vars so we don't depend on ADO branch sync)
    ablation_motion_branch: bool = os.environ.get("ABLATION_MOTION_BRANCH", "False").lower() in ("true", "1", "t")
    ablation_confounder: bool = os.environ.get("ABLATION_CONFOUNDER", "False").lower() in ("true", "1", "t")
    ablation_factorizer: bool = os.environ.get("ABLATION_FACTORIZER", "False").lower() in ("true", "1", "t")

    # Drive-JEPA ViT-L checkpoint and V-JEPA2 root path for loading pretrained weights
    vitl_checkpoint_path: str = "/dataset/camo_jepa/models/vitl_merge_3dataset_e50.pt"  # Đã move vào thư mục models
    vjepa2_root: str = "src/vjepa2"

    # FlowFormer++ checkpoint and root path
    motion_estimator_checkpoint_path: str = ".cache/checkpoints/motion_estimator/kitti_finetune_vf.pth"
    flowformer_root: str = "src/flowformer"

    # Motion encoder parameters
    flow_channels: int = 2
    motion_source: str = field(default_factory=lambda: os.environ.get("MOTION_SOURCE", "full"))
    motion_patch_size: int | None = field(default_factory=lambda: (
        int(os.environ["MOTION_PATCH_SIZE"]) if "MOTION_PATCH_SIZE" in os.environ else None
    ))
    motion_pos: bool | None = field(default_factory=_motion_pos_env)

    # Fusion parameters
    fusion_num_heads: int = 16
    fusion_scale: float = 1.0

    # Latent Factorizer parameters
    task_dim: int = 512
    enforce_orthogonality: bool = True

    # Confounder parameters
    confounder_dim: int = 128

    # Predictor parameters
    predictor_embed_dim: int = 384
    predictor_depth: int = 12
    predictor_num_heads: int = 12
    predictor_num_mask_tokens: int = 10
    predictor_confounder_mode: str = "add"

    # Masking parameters
    mask_ratio: float = 0.7

    # CaMo-JEPA training parameters
    output_checkpoint_path: str = f"{_RUN_DIR}/camo-jepa/checkpoints/camo.pt"
    output_log_dir: str = f"{_RUN_DIR}/camo-jepa/logs"
    pretrained: bool = True
    # Path to a checkpoint to RESUME training from (optimizer state + epoch are restored).
    # Set via env var RESUME_CHECKPOINT=<path_to_ckpt>. Leave empty to start fresh.
    resume_checkpoint_path: str = os.environ.get("RESUME_CHECKPOINT", "")
    latent_dim: int = 1024
    num_epochs: int = int(os.environ.get("EPOCHS", 50))
    n_steps_per_epoch: int = 100
    learning_rate: float = 0.0002
    target_ema_momentum: float = 0.99925
    # Loss weights
    jepa_loss_weight: float = 1.0
    orthogonality_loss_weight: float = 0.5
    reconstruction_loss_weight: float = 0.0

    @property
    def static_grid(self) -> tuple[int, int]:
        width, height = self.image_size
        return height // 16, width // 16

    @property
    def motion_stride(self) -> int:
        return self.motion_patch_size * (1 if self.motion_source == "full" else 8)

    @property
    def motion_grid(self) -> tuple[int, int]:
        width, height = self.image_size
        return height // self.motion_stride, width // self.motion_stride

    @property
    def motion_config(self) -> dict:
        return {
            "source": self.motion_source,
            "patch_size": self.motion_patch_size,
            "pos": self.motion_pos,
            "grid": self.motion_grid,
            "disabled": self.ablation_motion_branch,
        }

    def __post_init__(self) -> None:
        if self.history_length < 2:
            raise ValueError("history_length must be at least 2 for consecutive frame clips")
        if self.stride < 1:
            raise ValueError("stride must be positive")
        if len(self.image_size) != 2 or any(size < 1 for size in self.image_size):
            raise ValueError("image_size must be a positive (width, height) pair")
        if self.motion_source not in {"full", "coarse_px", "legacy_raw"}:
            raise ValueError("MOTION_SOURCE must be full, coarse_px or legacy_raw")
        if self.motion_source != "full" and not self.freeze_flow_estimator:
            raise ValueError("Only MOTION_SOURCE=full supports training FlowFormer++")
        if self.motion_patch_size is None:
            object.__setattr__(self, "motion_patch_size", 2 if self.motion_source == "coarse_px" else 16)
        if self.motion_pos is None:
            object.__setattr__(self, "motion_pos", self.motion_source != "legacy_raw")
        if self.motion_stride < 1 or any(size % 16 or size % self.motion_stride for size in self.image_size):
            raise ValueError("image_size must be divisible by ViT and motion patch strides")
        if self.latent_dim != 1024:
            raise ValueError("latent_dim must be 1024 to match the Drive-JEPA ViT-L encoder")
        if self.fusion_num_heads < 1:
            raise ValueError("fusion_num_heads must be positive")
        if not 0.0 < self.target_ema_momentum <= 1.0:
            raise ValueError("target_ema_momentum must be in (0, 1]")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        if self.predictor_embed_dim < 1 or self.predictor_depth < 1 or self.predictor_num_heads < 1:
            raise ValueError("predictor dimensions must be positive")
        if self.predictor_num_mask_tokens < 1:
            raise ValueError("predictor_num_mask_tokens must be positive")
        if not self.dataset_root:
            raise ValueError("dataset_root must not be empty")
        if not self.dataset_split:
            raise ValueError("dataset_split must not be empty")
        if not self.vitl_checkpoint_path:
            raise ValueError("vitl_checkpoint_path must not be empty")
        if not self.vjepa2_root:
            raise ValueError("vjepa2_root must not be empty")
        if not self.output_checkpoint_path:
            raise ValueError("output_checkpoint_path must not be empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
