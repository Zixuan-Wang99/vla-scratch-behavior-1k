"""
实际 safetensors 格式 (逐帧存储):
    frame_XXXXXX.images  — 单帧图像 (所有相机堆叠)
    frame_XXXXXX.state   — 单帧 state
    frame_XXXXXX.action  — 单帧 action
    __num_frames__       — 元数据: 总帧数
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional, List, Dict, Tuple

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
    from vla_scratch.datasets.behavior.config_fast import BehaviorPreprocessedConfig

logger = logging.getLogger(__name__)


class BehaviorPreprocessedDataset(torch.utils.data.Dataset):
    """
    从离线预处理后的 safetensors 文件中加载 BEHAVIOR-1K 数据.

    适配的 safetensors 格式:
        每个 shard 文件中包含逐帧命名的 key:
          frame_XXXXXX.images  — 图像 tensor
          frame_XXXXXX.state   — state tensor
          frame_XXXXXX.action  — action tensor (单帧)
          __num_frames__       — scalar, 该 shard 中的总帧数

    目录结构:
        preprocessed_root/
        ├── metadata.json (可选)
        ├── episode_XXXXXXXX/
        │   ├── shard_0000.safetensors
        │   ├── shard_0001.safetensors
        │   ├── ...
        │   └── texts.json          完成标记
        └── ...
    """

    def __init__(self, config: "BehaviorPreprocessedConfig"):
        self.config = config
        self.preprocessed_root = Path(config.preprocessed_root)
        self.cameras = config.cameras or ["head", "left_wrist", "right_wrist"]
        self.action_horizon = config.action_horizon or 10
        self.state_history = config.state_history or 1

        self.episodes = []
        # 全局 sample index: (ep_list_idx, shard_idx, frame_id_in_shard)
        self._sample_index: List[Tuple[int, int, int]] = []
        # 每个 episode 的 全局帧 offset (用于获取 text)
        self._ep_frame_offsets: List[int] = []

        self._discover_episodes()
        logger.info(
            f"BehaviorPreprocessedDataset: {len(self.episodes)} episodes, "
            f"{len(self._sample_index)} samples, "
            f"action_horizon={self.action_horizon}"
        )

    def _get_shard_frame_count(self, shard_path: Path) -> int:
        """获取单个 shard 中的帧数."""
        from safetensors import safe_open

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())

            # 读取 __num_frames__ 元数据
            if "__num_frames__" in keys:
                num_frames_tensor = f.get_tensor("__num_frames__")
                return int(num_frames_tensor.item())

            # 统计 frame_XXXXXX.images 的数量
            image_keys = [k for k in keys if k.endswith(".images")]
            if image_keys:
                return len(image_keys)

            # 统计 frame_XXXXXX.state 的数量
            state_keys = [k for k in keys if k.endswith(".state")]
            if state_keys:
                return len(state_keys)

            # 提取所有 frame index, 取 max + 1
            frame_ids = set()
            for k in keys:
                if k.startswith("frame_") and "." in k:
                    try:
                        fid = int(k.split(".")[0].split("_")[1])
                        frame_ids.add(fid)
                    except (ValueError, IndexError):
                        continue
            if frame_ids:
                return max(frame_ids) + 1

        return 0

    def _discover_episodes(self):
        """扫描所有已完成的 episode, 逐 shard 获取帧数."""
        if not self.preprocessed_root.exists():
            raise FileNotFoundError(
                f"Preprocessed root not found: {self.preprocessed_root}"
            )

        ep_dirs = sorted(self.preprocessed_root.glob("episode_*"))
        global_frame_offset = 0

        for ep_dir in ep_dirs:
            texts_path = ep_dir / "texts.json"
            if not texts_path.exists():
                continue

            with open(texts_path, "r") as f:
                texts = json.load(f)

            shard_files = sorted(ep_dir.glob("shard_*.safetensors"))
            if not shard_files:
                continue

            # 逐个 shard 获取帧数
            shard_infos = []  # [(shard_path, num_frames, start_frame_id)]
            for shard_path in shard_files:
                try:
                    n = self._get_shard_frame_count(shard_path)
                    if n > 0:
                        shard_infos.append((shard_path, n))
                except Exception as e:
                    logger.warning(f"Error reading {shard_path}: {e}")
                    continue

            if not shard_infos:
                logger.warning(f"Episode {ep_dir.name}: no valid shards, skipping")
                continue

            total_shard_frames = sum(n for _, n in shard_infos)
            num_frames = min(len(texts), total_shard_frames)

            ep_info = {
                "dir": ep_dir,
                "texts": texts,
                "num_frames": num_frames,
                "shard_infos": shard_infos,
            }
            self.episodes.append(ep_info)
            self._ep_frame_offsets.append(global_frame_offset)

            # 构建 sample index
            # 需要确定每个 shard 中 frame 的 ID 范围
            # shard 内 frame ID 可能不是从 0 开始的连续序列, 需要实际探测
            frames_added = 0
            for shard_idx, (shard_path, shard_n) in enumerate(shard_infos):
                for local_frame_id in range(shard_n):
                    if frames_added >= num_frames:
                        break
                    self._sample_index.append(
                        (len(self.episodes) - 1, shard_idx, local_frame_id)
                    )
                    frames_added += 1
                if frames_added >= num_frames:
                    break

            global_frame_offset += num_frames

    def __len__(self) -> int:
        return len(self._sample_index)

    def __getitem__(self, idx: int) -> dict:
        from safetensors import safe_open

        ep_list_idx, shard_idx, local_frame_id = self._sample_index[idx]
        ep_info = self.episodes[ep_list_idx]
        texts = ep_info["texts"]
        shard_path, shard_n = ep_info["shard_infos"][shard_idx]

        # 计算该帧在 episode 中的全局 frame index (用于获取 text)
        ep_global_frame = 0
        for si in range(shard_idx):
            ep_global_frame += ep_info["shard_infos"][si][1]
        ep_global_frame += local_frame_id

        frame_key_prefix = f"frame_{local_frame_id:06d}"

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            shard_keys = set(f.keys())

            # ---- Images ----
            img_key = f"{frame_key_prefix}.images"
            if img_key in shard_keys:
                img_tensor = f.get_tensor(img_key)
                # img_tensor 可能是:
                #   [num_cam, C, H, W] 或 [num_cam, H, W, C] 或 [C, H, W] (单相机)
                if img_tensor.ndim == 3:
                    # 单张图或已 stack 的单相机, 加一个 cam 维度
                    img_tensor = img_tensor.unsqueeze(0)
                # 确保 CHW 格式
                if img_tensor.ndim == 4 and img_tensor.shape[-1] == 3 and img_tensor.shape[1] != 3:
                    img_tensor = img_tensor.permute(0, 3, 1, 2)  # NHWC -> NCHW
            else:
                raise ValueError(
                    f"Image key '{img_key}' not found in {shard_path}. "
                    f"Sample keys (first 10): {sorted(list(shard_keys))[:10]}"
                )

            img_mask = torch.ones((img_tensor.shape[0], 1), dtype=torch.bool)

            # ---- State ----
            state_key = f"{frame_key_prefix}.state"
            if state_key in shard_keys:
                state = f.get_tensor(state_key).float()
                if state.ndim == 1:
                    state = state.unsqueeze(0)  # [state_dim] -> [1, state_dim]
            else:
                state = torch.zeros(1, 23)

            # ---- Action ----
            # 单帧 action, 需要构建 action_horizon chunk
            action_key = f"{frame_key_prefix}.action"
            if action_key in shard_keys:
                single_action = f.get_tensor(action_key).float()
                # single_action: [action_dim]

                if single_action.ndim == 1:
                    # 构建 action horizon: 从当前帧开始取后续 action_horizon 个帧
                    action_list = [single_action]
                    for h in range(1, self.action_horizon):
                        future_frame_id = local_frame_id + h
                        future_key = f"frame_{future_frame_id:06d}.action"
                        if future_key in shard_keys:
                            action_list.append(f.get_tensor(future_key).float())
                        else:
                            # 超出当前 shard 范围, 用最后一个 action 填充
                            action_list.append(action_list[-1])
                    actions = torch.stack(action_list, dim=0)  # [action_horizon, action_dim]
                elif single_action.ndim == 2:
                    # 已经是 [horizon, action_dim] 格式
                    actions = single_action
                    if actions.shape[0] > self.action_horizon:
                        actions = actions[:self.action_horizon]
                    elif actions.shape[0] < self.action_horizon:
                        pad_len = self.action_horizon - actions.shape[0]
                        actions = torch.cat(
                            [actions, actions[-1:].expand(pad_len, -1)], dim=0
                        )
                else:
                    raise ValueError(
                        f"Unexpected action shape {single_action.shape} at {action_key}"
                    )
            else:
                raise ValueError(
                    f"Action key '{action_key}' not found in {shard_path}"
                )

        # ---- Task text ----
        task_str = ""
        if ep_global_frame < len(texts):
            task_str = texts[ep_global_frame]
        elif texts:
            task_str = texts[-1]

        return {
            PROCESSED_IMAGE_KEY: img_tensor,       # [num_cam, C, H, W]
            PROCESSED_IMAGE_MASK_KEY: img_mask,     # [num_cam, 1] bool
            PROCESSED_STATE_KEY: state,             # [1, state_dim] float32
            PROCESSED_ACTION_KEY: actions,          # [action_horizon, action_dim] float32
            TASK_KEY: task_str,
        }