#!/usr/bin/env python3
"""
P0: 离线预处理脚本 — 将 BEHAVIOR-1K 视频数据预提取为 safetensors 格式

支持:
  - --max_episodes N       只转前 N 个 episode
  - --episode_ids 0 1 5    只转指定 episode（按 task 内的相对索引）
  - --tasks task_a task_b  只转指定 task
  - 可多次运行，增量追加（已存在的 episode 会跳过）

使用示例:
  # 先转 5 个 episode 验证流程
  python3 scripts/p0_preprocess_behavior.py \
    --src_root /mnt/bn/robot-mllm-data-lf-3/mlx/users/chenjunting/data/2025-challenge-demos \
    --dst_root /mnt/bn/navigation-vla-data-1/mobile_manipulation/ \
    --repo_id 2025-challenge-demos \
    --max_episodes 5 \
    --num_workers 16

  # 转完验证没问题后，转全部（已完成的会自动跳过）
  python scripts/p0_preprocess_behavior.py \
    --src_root /mnt/bn/.../2025-challenge-demos \
    --dst_root /mnt/bn/.../preprocessed_224 \
    --repo_id 2025-challenge-demos \
    --num_workers 16
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess BEHAVIOR-1K videos to safetensors")
    parser.add_argument("--src_root", type=str, required=True,
                        help="Root directory of the BEHAVIOR-1K dataset (LeRobot format)")
    parser.add_argument("--dst_root", type=str, required=True,
                        help="Output directory for preprocessed data")
    parser.add_argument("--repo_id", type=str, default="2025-challenge-demos",
                        help="LeRobot repo_id")
    parser.add_argument("--target_size", type=int, default=224,
                        help="Target image size (square)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel workers for processing episodes")
    parser.add_argument("--tasks", type=str, nargs="*", default=None,
                        help="Specific tasks to process (None = all)")
    parser.add_argument("--fine_grained_level", type=int, default=0,
                        help="Fine-grained level for task text")
    parser.add_argument("--modalities", type=str, nargs="*", default=["rgb"],
                        help="Modalities to extract")
    parser.add_argument("--cameras", type=str, nargs="*", default=["head", "left_wrist", "right_wrist"],
                        help="Cameras to extract")
    parser.add_argument("--chunk_size", type=int, default=500,
                        help="Number of frames per safetensors shard")
    parser.add_argument("--max_episodes", type=int, default=None,
                        help="Only process the first N episodes (None = all)")
    parser.add_argument("--episode_ids", type=int, nargs="*", default=None,
                        help="Only process specific episode indices (absolute episode_index in dataset)")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip episodes that already have output (default: True, for incremental runs)")
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false",
                        help="Force re-process all episodes even if output exists")
    return parser.parse_args()


def process_single_episode(
    src_root: str,
    dst_root: str,
    repo_id: str,
    episode_idx: int,
    target_size: int,
    cameras: List[str],
    fine_grained_level: int,
    chunk_size: int,
    skip_existing: bool,
) -> Dict:
    """Process a single episode: decode all video frames → resize → save as safetensors."""
    dst_path = Path(dst_root) / f"episode_{episode_idx:08d}"
    
    # 增量运 --> 如果已存在且 texts.json --> 说明之前已完整处理过, 跳过
    if skip_existing and dst_path.exists() and (dst_path / "texts.json").exists():
        # 读取已有信息
        try:
            with open(dst_path / "texts.json", "r") as f:
                texts = json.load(f)
            return {
                "episode_idx": episode_idx,
                "status": "skipped_existing",
                "num_frames": len(texts),
            }
        except Exception:
            pass  

    try:
        from safetensors.torch import save_file
    except ImportError:
        raise ImportError("Please install safetensors: pip install safetensors")
    
    from behavior.learning.datas.dataset import BehaviorLeRobotDataset
    
    src_path = Path(src_root)
    dst_path.mkdir(parents=True, exist_ok=True)
    
    # Create dataset for sequential access to this episode
    try:
        dataset = BehaviorLeRobotDataset(
            repo_id=repo_id,
            root=src_path,
            local_only=True,
            check_files=False,
            check_timestamp_sync=False,
            modalities=["rgb"],
            cameras=cameras,
            chunk_streaming_using_keyframe=False,
            shuffle=False,
            fine_grained_level=fine_grained_level,
        )
    except Exception as e:
        return {"episode_idx": episode_idx, "status": "error", "error": f"dataset init: {e}"}
    
    # Find frames belonging to this episode
    if episode_idx not in dataset.episode_data_index_pos:
        return {"episode_idx": episode_idx, "status": "skipped", "reason": "not found in dataset"}
    
    pos = dataset.episode_data_index_pos[episode_idx]
    start_idx = dataset.episode_data_index["from"][pos].item()
    end_idx = dataset.episode_data_index["to"][pos].item()
    num_frames = end_idx - start_idx
    
    image_keys = [f"observation.images.rgb.{cam}" for cam in cameras]
    
    all_texts = []
    shard_idx = 0
    shard_tensors = {}
    frames_in_shard = 0
    
    for local_idx in range(num_frames):
        global_idx = start_idx + local_idx
        try:
            item = dataset[global_idx]
        except Exception as e:
            print(f"  [warn] episode {episode_idx}, frame {local_idx}: {e}")
            continue
        
        # --- Images (P1 optimized: single format conversion) ---
        images_list = []
        for key in image_keys:
            if key in item and item[key] is not None:
                img = item[key]
                if isinstance(img, np.ndarray):
                    img = torch.from_numpy(img)
                if img.ndim == 3 and img.shape[-1] == 3:
                    img = img.permute(2, 0, 1)
                if img.dtype == torch.uint8:
                    img = img.float() / 255.0
                elif img.dtype == torch.float64:
                    img = img.float()
                elif img.dtype == torch.float32 and img.max() > 1.0:
                    img = img / 255.0
                h, w = img.shape[-2:]
                if (h, w) != (target_size, target_size):
                    img = TF.resize(img, [target_size, target_size], antialias=True)
                img = (img * 255).clamp(0, 255).to(torch.uint8)
                images_list.append(img)
        
        if len(images_list) == 0:
            continue
        
        img_tensor = torch.stack(images_list, dim=0)  # [num_cam, C, H, W]
        
        # --- State ---
        state = item.get("observation.state")
        if state is None:
            state = torch.zeros(23, dtype=torch.float32)
        elif isinstance(state, np.ndarray):
            state = torch.from_numpy(state).float()
        else:
            state = state.float()
        if state.ndim > 1:
            state = state.squeeze(0)
        
        # --- Action ---
        action = item.get("action")
        if action is not None:
            if isinstance(action, np.ndarray):
                action = torch.from_numpy(action).float()
            else:
                action = action.float()
        
        # --- Task text ---
        task_text = item.get("task", "")
        subtask_text = item.get("subtask", "")
        all_texts.append({
            "frame_idx": local_idx,
            "task": task_text if task_text else "",
            "subtask": subtask_text if subtask_text else "",
        })
        
        # --- Accumulate into shard ---
        prefix = f"frame_{frames_in_shard:06d}"
        shard_tensors[f"{prefix}.images"] = img_tensor
        shard_tensors[f"{prefix}.state"] = state
        if action is not None:
            shard_tensors[f"{prefix}.action"] = action
        
        frames_in_shard += 1
        
        if frames_in_shard >= chunk_size:
            shard_tensors["__num_frames__"] = torch.tensor([frames_in_shard], dtype=torch.int64)
            save_file(shard_tensors, dst_path / f"shard_{shard_idx:04d}.safetensors")
            shard_tensors = {}
            frames_in_shard = 0
            shard_idx += 1
    
    # Save remaining frames
    if frames_in_shard > 0:
        shard_tensors["__num_frames__"] = torch.tensor([frames_in_shard], dtype=torch.int64)
        save_file(shard_tensors, dst_path / f"shard_{shard_idx:04d}.safetensors")
        shard_idx += 1
    
    # Save texts (texts.json 是完成标记，最后写)
    with open(dst_path / "texts.json", "w") as f:
        json.dump(all_texts, f, ensure_ascii=False)
    
    return {
        "episode_idx": episode_idx,
        "status": "ok",
        "num_frames": num_frames,
        "num_shards": shard_idx,
        "num_cameras": len(cameras),
    }


def main():
    args = parse_args()
    
    print(f"=== BEHAVIOR-1K Preprocessing ===")
    print(f"Source:    {args.src_root}")
    print(f"Output:    {args.dst_root}")
    print(f"Target:    {args.target_size}x{args.target_size}")
    print(f"Workers:   {args.num_workers}")
    if args.max_episodes is not None:
        print(f"Limit:     first {args.max_episodes} episodes")
    if args.episode_ids is not None:
        print(f"Episodes:  {args.episode_ids}")
    print(f"Skip existing: {args.skip_existing}")
    print()
    
    from behavior.learning.datas.dataset import BehaviorLeRobotDataset
    
    print("Loading metadata to enumerate episodes...")
    dataset = BehaviorLeRobotDataset(
        repo_id=args.repo_id,
        root=args.src_root,
        local_only=True,
        check_files=False,
        check_timestamp_sync=False,
        modalities=args.modalities,
        cameras=args.cameras,
        tasks=args.tasks,
        chunk_streaming_using_keyframe=False,
        shuffle=False,
        fine_grained_level=args.fine_grained_level,
    )
    all_episodes = sorted(dataset.episodes)
    print(f"Found {len(all_episodes)} total episodes in dataset")
    
    # ===== 筛选 episode =====
    if args.episode_ids is not None:
        # 用户指定了具体的 episode indices
        episodes = [ep for ep in all_episodes if ep in args.episode_ids]
        print(f"Filtered to {len(episodes)} episodes by --episode_ids")
    elif args.max_episodes is not None:
        episodes = all_episodes[:args.max_episodes]
        print(f"Taking first {len(episodes)} episodes by --max_episodes")
    else:
        episodes = all_episodes
    
    del dataset  # Free memory before forking
    
    os.makedirs(args.dst_root, exist_ok=True)
    
    # Process episodes
    results = []
    
    if args.num_workers <= 1:
        for ep_idx in tqdm(episodes, desc="Processing episodes"):
            result = process_single_episode(
                src_root=args.src_root,
                dst_root=args.dst_root,
                repo_id=args.repo_id,
                episode_idx=ep_idx,
                target_size=args.target_size,
                cameras=args.cameras,
                fine_grained_level=args.fine_grained_level,
                chunk_size=args.chunk_size,
                skip_existing=args.skip_existing,
            )
            results.append(result)
            if result["status"] == "ok":
                tqdm.write(f"  ✓ Episode {ep_idx}: {result['num_frames']} frames, {result['num_shards']} shards")
            elif result["status"] == "skipped_existing":
                tqdm.write(f"  ⏭ Episode {ep_idx}: already exists ({result['num_frames']} frames), skipped")
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {}
            for ep_idx in episodes:
                future = executor.submit(
                    process_single_episode,
                    src_root=args.src_root,
                    dst_root=args.dst_root,
                    repo_id=args.repo_id,
                    episode_idx=ep_idx,
                    target_size=args.target_size,
                    cameras=args.cameras,
                    fine_grained_level=args.fine_grained_level,
                    chunk_size=args.chunk_size,
                    skip_existing=args.skip_existing,
                )
                futures[future] = ep_idx
            
            with tqdm(total=len(futures), desc="Processing episodes") as pbar:
                for future in as_completed(futures):
                    ep_idx = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        if result["status"] == "ok":
                            pbar.write(f"  ✓ Episode {ep_idx}: {result['num_frames']} frames")
                        elif result["status"] == "skipped_existing":
                            pbar.write(f"  ⏭ Episode {ep_idx}: skipped (already exists)")
                    except Exception as e:
                        print(f"\n  ✗ Episode {ep_idx}: ERROR - {e}")
                        results.append({
                            "episode_idx": ep_idx,
                            "status": "error",
                            "error": str(e),
                        })
                    pbar.update(1)
    
    # ===== Save / Update global metadata =====
    metadata_path = Path(args.dst_root) / "metadata.json"
    
    # Load existing metadata if present (for incremental updates)
    existing_episodes = {}
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            existing_meta = json.load(f)
        existing_episodes = {
            ep["episode_idx"]: ep for ep in existing_meta.get("episodes", [])
        }
    
    # Merge: update with new results, keep existing if skipped
    for r in results:
        if r["status"] in ("ok", "skipped_existing"):
            existing_episodes[r["episode_idx"]] = r
    
    all_episode_results = sorted(existing_episodes.values(), key=lambda x: x["episode_idx"])
    total_frames = sum(r.get("num_frames", 0) for r in all_episode_results)
    
    metadata = {
        "source_root": args.src_root,
        "repo_id": args.repo_id,
        "target_size": args.target_size,
        "cameras": args.cameras,
        "fine_grained_level": args.fine_grained_level,
        "num_episodes": len(all_episode_results),
        "total_frames": total_frames,
        "chunk_size": args.chunk_size,
        "episodes": all_episode_results,
    }
    
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Print summary
    ok_count = sum(1 for r in results if r["status"] == "ok")
    skip_count = sum(1 for r in results if r["status"] == "skipped_existing")
    err_count = sum(1 for r in results if r["status"] == "error")
    
    print(f"\n=== Done ===")
    print(f"New:     {ok_count} episodes processed")
    print(f"Skipped: {skip_count} episodes (already existed)")
    print(f"Errors:  {err_count} episodes failed")
    print(f"Total in metadata: {len(all_episode_results)} episodes, {total_frames} frames")
    
    if err_count > 0:
        print("\nFailed episodes:")
        for r in results:
            if r["status"] == "error":
                print(f"  - Episode {r['episode_idx']}: {r.get('error', 'unknown')}")


if __name__ == "__main__":
    main()
