"""
BEHAVIOR-1K dataset wrapper for vla-scratch.

This module adapts the BehaviorLeRobotDataset from the behavior package to the vla-scratch data pipeline.

The BehaviorLeRobotDataset handles:
  - Local-only data loading (no HuggingFace downloads)
  - Keyframe-based chunk streaming
  - Multi-modality support (RGB, depth, segmentation)
  - Fine-grained instruction levels (global / subtask / skill)

This wrapper maps its output to the standardized vla-scratch data keys.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, List

import torch
import numpy as np

from vla_scratch.transforms.data_keys import (
    PROCESSED_STATE_KEY,
    PROCESSED_ACTION_KEY,
    PROCESSED_IMAGE_KEY,
    PROCESSED_IMAGE_MASK_KEY,
    TASK_KEY,
)

if TYPE_CHECKING:
    from vla_scratch.datasets.behavior.config import BehaviorConfig

logger = logging.getLogger(__name__)


class BehaviorDataset(torch.utils.data.Dataset):
    """Wraps the BEHAVIOR-1K BehaviorLeRobotDataset for vla-scratch training.

    Loads data via the `behavior.learning.datas.dataset.BehaviorLeRobotDataset`
    class (from the behavior package), then maps fields to standardized keys
    expected by the vla-scratch transform pipeline.

    Expected observations returned by BehaviorLeRobotDataset:
      - observation.images.rgb.head  (egocentric camera)
      - observation.images.rgb.left_wrist
      - observation.images.rgb.right_wrist
      - observation.state (robot proprioceptive state, 23-dim)
      - action (action chunk, action_horizon x action_dim)
      - prompt (task language instruction)
      - subtask (optional, if fine_grained_level > 0)
    """

    # Default FPS for BEHAVIOR-1K datasets
    BEHAVIOR_FPS = 30.0

    def __init__(self, config: "BehaviorConfig"):
        self.config = config
        self.action_horizon = config.action_horizon or 32
        self.state_history = config.state_history or 0
        self.target_img_size = (224, 224)
        # Import BehaviorLeRobotDataset from the behavior package
        try:
            from behavior.learning.datas.dataset import BehaviorLeRobotDataset
        except ImportError as e:
            raise ImportError(
                "Could not import BehaviorLeRobotDataset. "
                "Make sure the `behavior` package is installed. "
                "See: https://github.com/StanfordVL/BEHAVIOR-1K"
            ) from e

        # Build delta_timestamps for action keys
        delta_timestamps = {
            "action": [
                t / self.BEHAVIOR_FPS for t in range(self.action_horizon)
            ],
        }

        # Build extra kwargs
        extra_kwargs = {}
        if config.skill_list != ["all"]:
            extra_kwargs["skill_list"] = config.skill_list

        logger.info(
            f"Creating BehaviorLeRobotDataset: "
            f"repo_id={config.repo_id}, "
            f"root={config.behavior_dataset_root}, "
            f"tasks={config.tasks}, "
            f"fine_grained_level={config.fine_grained_level}, "
            f"action_horizon={self.action_horizon}"
        )

        self.dataset = BehaviorLeRobotDataset(
            repo_id=config.repo_id,
            root=config.behavior_dataset_root,
            tolerance_s=config.tolerance_s,
            tasks=config.tasks,
            modalities=config.modalities,
            local_only=True,
            check_files=False,
            check_timestamp_sync=False,
            delta_timestamps=delta_timestamps,
            episodes=config.episodes_index,
            chunk_streaming_using_keyframe=config.chunk_streaming_using_keyframe,
            shuffle=config.shuffle,
            fine_grained_level=config.fine_grained_level,
            return_seg_instance=config.return_seg_instance,
            train_rgb_type=config.train_rgb_type,
            **extra_kwargs,
        )

        logger.info(f"BehaviorDataset created with {len(self.dataset)} samples")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]

        # ---- Images ----
        images = []
        image_keys = [
            "observation.images.rgb.head",
            "observation.images.rgb.left_wrist",
            "observation.images.rgb.right_wrist",
        ]
        for key in image_keys:
            if key in item and item[key] is not None:
                img = item[key]
                if isinstance(img, np.ndarray):
                    img = torch.from_numpy(img)
                if img.dtype == torch.float32 or img.dtype == torch.float64:
                    img = (img * 255).clamp(0, 255).to(torch.uint8)

                import torchvision.transforms.functional as TF
                if img.dtype == torch.uint8:
                    img = img.float() / 255.0
                h, w = img.shape[-2:]
                if (h, w) != self.target_img_size:       # (224, 224)
                    img = TF.resize(img, list(self.target_img_size), antialias=True)
                    
                img = (img * 255).clamp(0, 255).to(torch.uint8)

                images.append(img)

        if len(images) == 0:
            raise ValueError(
                f"No images found in BEHAVIOR-1K sample at index {idx}. "
                f"Available keys: {list(item.keys())}"
            )

        # Stack cameras: [num_cam, C, H, W]
        img_tensor = torch.stack(images, dim=0)

        if img_tensor.ndim == 4 and img_tensor.shape[-1] == 3:
            img_tensor = img_tensor.permute(0, 3, 1, 2)

        img_mask = torch.ones((img_tensor.shape[0], 1), dtype=torch.bool)

        # ---- State ----
        state = item.get("observation.state")
        if state is None:
            state = item.get("observation/state", item.get("state"))
        if state is not None:
            if isinstance(state, np.ndarray):
                state = torch.from_numpy(state)
            state = state.float()
            if state.ndim == 1:
                state = state.unsqueeze(0)
        else:
            logger.warning(f"No state found for sample {idx}, using zeros")
            state = torch.zeros(1, 23)

        # ---- Actions ----
        actions = item.get("action")
        if actions is None:
            actions = item.get("actions")
        if actions is not None:
            if isinstance(actions, np.ndarray):
                actions = torch.from_numpy(actions)
            actions = actions.float()
        else:
            raise ValueError(
                f"No action found in BEHAVIOR-1K sample at index {idx}"
            )

        # ---- Prompt / Task ----
        prompt = item.get("prompt", "")
        if prompt is None:
            prompt = ""
        subtask = item.get("subtask", None)
        if subtask is not None and isinstance(subtask, str) and len(subtask) > 0:
            task_str = subtask
        else:
            task_str = prompt

        processed = {
            PROCESSED_IMAGE_KEY: img_tensor,
            PROCESSED_IMAGE_MASK_KEY: img_mask,
            PROCESSED_STATE_KEY: state,
            PROCESSED_ACTION_KEY: actions,
            TASK_KEY: task_str,
        }
        return processed


class MultiBehaviorDataset(torch.utils.data.Dataset):
    """Multi-dataset wrapper for BEHAVIOR-1K, supporting weighted sampling
    across multiple task/config combinations.

    Ported from merge-openpi-comet's MultiBehaviorLeRobotDataset.
    """

    def __init__(
        self,
        datasets: List[BehaviorDataset],
        sample_weights: Optional[List[float]] = None,
    ):
        self.datasets = datasets
        self.cumulative_sizes = []
        total = 0
        for ds in datasets:
            total += len(ds)
            self.cumulative_sizes.append(total)

        if sample_weights is not None:
            assert len(sample_weights) == len(datasets)
            total_w = sum(sample_weights)
            self.sample_probs = [w / total_w for w in sample_weights]
        else:
            self.sample_probs = [len(ds) / total for ds in datasets]

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> dict:
        dataset_idx = np.random.choice(len(self.datasets), p=self.sample_probs)
        local_idx = np.random.randint(0, len(self.datasets[dataset_idx]))
        return self.datasets[dataset_idx][local_idx]