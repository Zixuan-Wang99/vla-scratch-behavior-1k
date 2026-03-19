from dataclasses import dataclass, field
from typing import List, Optional

from vla_scratch.datasets.config import DataConfig
from hydra.core.config_store import ConfigStore


@dataclass
class BehaviorConfig(DataConfig):
    """
    Configuration for BEHAVIOR-1K dataset loading.

    Key fields ported from openpi-comet's data_config.py:
    - behavior_dataset_root: local path to the BEHAVIOR-1K demo data
    - repo_id: LeRobot-style repository id, e.g. "behavior-1k/2025-challenge-demos"
    - tasks: list of task names to filter (None means all tasks)
    - episodes_index: which episode indices to include (None means all)
    - modalities: which observation modalities to load (default: ["rgb"])
    - tolerance_s: timestamp tolerance for frame alignment
    - fine_grained_level: 0=global instruction, 1=subtask, 2=skill
    - return_seg_instance: whether to include segmentation data
    - train_rgb_type: "regular", "box", or "point"
    - skill_list: list of skill names to filter (["all"] means no filter)
    """
    _target_: str = "vla_scratch.datasets.behavior.dataset.BehaviorDataset"

    repo_id: str = "2025-challenge-demos"
    behavior_dataset_root: str = "/mnt/bn/robot-mllm-data-lf-3/mlx/users/chenjunting/repo/DATASETS/behavior/"
    norm_stats_path: Optional[str] = None

    # Episode / task filtering
    tasks: Optional[List[str]] = None
    episodes_index: Optional[List[int]] = None

    # Observation modalities
    modalities: List[str] = field(default_factory=lambda: ["rgb"])

    # Timestamp tolerance for frame alignment
    tolerance_s: float = 1e-4

    # Fine-grained instruction level: 0=global, 1=subtask, 2=skill
    fine_grained_level: int = 0

    # Segmentation instance support
    return_seg_instance: bool = False

    # RGB type: "regular" | "box" | "point"
    train_rgb_type: str = "regular"

    # Skill filtering (["all"] means load all skills)
    skill_list: List[str] = field(default_factory=lambda: ["all"])

    # Whether to use keyframe-based chunk streaming
    chunk_streaming_using_keyframe: bool = True

    # Whether to shuffle within the dataset
    shuffle: bool = True


# Default config for BEHAVIOR-1K
behavior_config = BehaviorConfig()

cs = ConfigStore.instance()
cs.store(name="behavior-1k", node=behavior_config, group="data")



@dataclass
class BehaviorPreprocessedConfig(DataConfig):
    """Configuration for loading preprocessed BEHAVIOR-1K data (safetensors format).
    
    Use this config with `data=behavior-1k-fast` to skip runtime video decoding.
    Requires running p0_preprocess_behavior.py first.
    """
    _target_: str = "vla_scratch.datasets.behavior.dataset_fast.BehaviorPreprocessedDataset"
    
    # Path to the preprocessed safetensors directory
    preprocessed_root: str = "/mnt/bn/navigation-vla-data-1/mobile_manipulation/preproess_behavior_datasets/"
    
    action_horizon: int = 10
    state_history: int = 1

    cameras: List[str] = field(
        default_factory=lambda: ["head", "left_wrist", "right_wrist"]
    )
    # Normalization stats (same as original BehaviorConfig)
    norm_stats_path: Optional[str] = None


# Register with Hydra — use `data=behavior-1k-fast`
behavior_fast_config = BehaviorPreprocessedConfig()

cs = ConfigStore.instance()
cs.store(name="behavior-1k-fast", node=behavior_fast_config, group="data")
