"""
BEHAVIOR-1K dataset wrapper for vla-scratch.

This module adapts the BehaviorLeRobotDataset from the behavior package to the vla-scratch data pipeline.

The BehaviorLeRobotDataset handles:
  - Local-only data loading (no HuggingFace downloads)
  - Keyframe-based chunk streaming
  - Multi-modality support (RGB, depth, segmentation)
  - Fine-grained instruction levels (global / subtask / skill)

This wrapper maps its output to the standardized vla-scratch data keys.

=== MODIFIED: Subtask CE loss via generation_answer ===
Changes:
  1. task = always the GLOBAL task description (orchestrators level 0),
     regardless of fine_grained_level. This provides high-level context.
  2. subtask = skill-level annotation from _get_skill_subtask().
     This is placed into generation_answer (assistant content in ChatML)
     so the existing CE loss pipeline automatically supervises it.
  3. Debug logging added to verify subtask extraction on first sample.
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
    GENERATION_ANSWER_KEY,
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

    === Subtask CE Loss Strategy ===
    - task (TASK_KEY): Always the GLOBAL task description from orchestrators level 0.
      This goes into the user message in ChatML, providing high-level context.
    - generation_answer (GENERATION_ANSWER_KEY): The skill-level subtask text.
      This goes into the assistant message in ChatML. The existing
      assistant_content_mask → target_ids → CE loss mechanism in bridge.py
      automatically computes cross-entropy loss on these tokens.
    """

    # Default FPS for BEHAVIOR-1K datasets
    BEHAVIOR_FPS = 30.0

    def __init__(self, config: "BehaviorConfig"):
        self.config = config
        self.action_horizon = config.action_horizon or 32
        self.state_history = config.state_history or 0
        self.target_img_size = (224, 224)
        self._logged_first_sample = False  # For debug logging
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

        # === Check if skill_subtask_sizes was populated (debug) ===
        n_total = len(self.dataset.skill_subtask_sizes) if hasattr(self.dataset, 'skill_subtask_sizes') else -1
        n_episodes = self.dataset.num_episodes if hasattr(self.dataset, 'num_episodes') else '?'
        logger.info(
            f"BehaviorDataset created with {len(self.dataset)} samples, "
            f"{n_episodes} episodes total, "
            f"{n_total} episodes have skill subtask annotations"
        )
        if n_total == 0:
            logger.warning(
                "⚠️  0 episodes have skill subtask annotations! "
                "All subtasks will fall back to the global task."
            )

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

        # ---- Task / Subtask ----
        # "task" field from BehaviorLeRobotDataset uses _get_fine_grained_task()
        #   → depends on fine_grained_level (0=global, 1=skill, 2=subtask)
        # "subtask" field uses _get_skill_subtask()
        #   → skill-level annotation like "move to radio", "pick up kettle from counter"
        #   → falls back to _get_fine_grained_task() if no skill annotation

        task_from_data = item.get("task", "")
        subtask_from_data = item.get("subtask", "")
        prompt_from_data = item.get("prompt", "")

        if task_from_data is None:
            task_from_data = ""
        if subtask_from_data is None:
            subtask_from_data = ""
        if prompt_from_data is None:
            prompt_from_data = ""

        # === Strategy ===
        # task_str: Use the global task description for user content (high-level context).
        #   - "prompt" is the raw global task from orchestrators level 0
        #   - "task" depends on fine_grained_level and may be skill/subtask level
        #   - We prefer "prompt" if available, otherwise "task"
        #
        # generation_answer_str: Use the skill-level subtask for assistant content (CE loss).
        #   - "subtask" from _get_skill_subtask() gives skill-level annotations
        #   - If subtask == task (fallback case), it means no real subtask was extracted
        #   - In that case, we still use it but log a warning

        # Get the global task description
        # "prompt" in BehaviorLeRobotDataset is always the level-0 global task
        # If fine_grained_level > 0, "task" might be a more granular level
        task_str = prompt_from_data if prompt_from_data else task_from_data

        # Get subtask for CE loss target
        subtask_str = subtask_from_data.strip() if subtask_from_data else ""
        
        # Build generation_answer from subtask
        if subtask_str and subtask_str != task_str:
            # Real subtask extracted - different from global task
            generation_answer_str = f"Subtask: {subtask_str}"
        elif subtask_str:
            # Subtask == task (fallback case, likely bug in skill_annotation_to_subtask)
            # Still use it - the model will learn to predict the task description
            generation_answer_str = f"Subtask: {subtask_str}"
        else:
            # No subtask available
            generation_answer_str = ""

        # === Debug: log first sample to verify extraction ===
        if not self._logged_first_sample:
            self._logged_first_sample = True
            logger.info(
                f"[BehaviorDataset FIRST SAMPLE] "
                f"task='{task_str[:120]}' | "
                f"subtask='{subtask_str[:120]}' | "
                f"prompt='{prompt_from_data[:120]}' | "
                f"task_from_data='{task_from_data[:120]}' | "
                f"generation_answer='{generation_answer_str[:120]}' | "
                f"same_as_task={subtask_str == task_str}"
            )

        processed = {
            PROCESSED_IMAGE_KEY: img_tensor,
            PROCESSED_IMAGE_MASK_KEY: img_mask,
            PROCESSED_STATE_KEY: state,
            PROCESSED_ACTION_KEY: actions,
            TASK_KEY: task_str,
            GENERATION_ANSWER_KEY: generation_answer_str,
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
