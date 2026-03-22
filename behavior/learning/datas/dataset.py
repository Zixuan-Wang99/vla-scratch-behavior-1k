import bisect
from collections import defaultdict
from collections.abc import Callable, Iterable
import json
import os
from pathlib import Path
import random
import time
import re
import datasets
from datasets import load_dataset
from huggingface_hub import snapshot_download
from lerobot.constants import HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.utils import EPISODES_PATH
from lerobot.datasets.utils import EPISODES_STATS_PATH
from lerobot.datasets.utils import STATS_PATH
from lerobot.datasets.utils import TASKS_PATH
from lerobot.datasets.utils import backward_compatible_episodes_stats
from lerobot.datasets.utils import cast_stats_to_numpy
from lerobot.datasets.utils import check_delta_timestamps
from lerobot.datasets.utils import check_timestamps_sync
from lerobot.datasets.utils import check_version_compatibility
from lerobot.datasets.utils import get_delta_indices
from lerobot.datasets.utils import get_episode_data_index
from lerobot.datasets.utils import get_safe_version
from lerobot.datasets.utils import is_valid_version
from lerobot.datasets.utils import load_info
from lerobot.datasets.utils import load_json
from lerobot.datasets.utils import load_jsonlines
from lerobot.datasets.video_utils import get_safe_default_codec
import numpy as np
from omnigibson.learning.utils.eval_utils import ROBOT_CAMERA_NAMES
from omnigibson.learning.utils.eval_utils import TASK_NAMES_TO_INDICES
from omnigibson.learning.utils.lerobot_utils import aggregate_stats
from omnigibson.learning.utils.lerobot_utils import decode_video_frames
from omnigibson.learning.utils.lerobot_utils import hf_transform_to_torch
from omnigibson.learning.utils.obs_utils import OBS_LOADER_MAP
from omnigibson.learning.utils.obs_utils import instance_id_to_instance
from omnigibson.utils.ui_utils import create_module_logger
import packaging.version
import torch as th
from torch.utils.data import Dataset
from torch.utils.data import get_worker_info
import traceback     

ANNOTATIONS_PATH = "annotations"
ORCHESTRATORS_PATH = "orchestrators"
logger = create_module_logger("BehaviorLeRobotDataset")


class BehaviorLeRobotDataset(LeRobotDataset):
    """
    BehaviorLeRobotDataset is a customized dataset class for loading and managing LeRobot datasets,
    with additional filtering and loading options tailored for the BEHAVIOR-1K benchmark.
    This class extends LeRobotDataset and introduces the following customizations:
        - Task-based filtering: Load only episodes corresponding to specific tasks.
        - Modality and camera selection: Load only specified modalities (e.g., "rgb", "depth", "seg_instance_id")
          and cameras (e.g., "left_wrist", "right_wrist", "head").
        - Ability to download and use additional annotation and metainfo files.
        - Local-only mode: Optionally restrict dataset usage to local files, disabling downloads.
        - Optional batch streaming using keyframe for faster access.
    These customizations allow for more efficient and targeted dataset usage in the context of B1K tasks
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = "pyav",
        batch_encoding_size: int = 1,
        # === Customized arguments for BehaviorLeRobotDataset ===
        tasks: Iterable[str] = None,
        modalities: Iterable[str] = None,
        cameras: Iterable[str] = None,
        local_only: bool = False,
        check_files: bool = True,
        check_timestamp_sync: bool = True,
        chunk_streaming_using_keyframe: bool = True,
        shuffle: bool = True,
        seed: int = 42,
        fine_grained_level: int = 0,  # 0, 1, 2, 3
        train_rgb_type: str = "regular",  # regular | bbox | point
        return_seg_instance: bool = False,
        skill_list: list[str] = ["all"],
    ):
        """
        Custom args:
            episodes (List[int]): list of episodes to use PER TASK.
                NOTE: This is different from the actual episode indices in the dataset.
                Rather, this is meant to be used for train/val split, or loading a specific amount of partial data.
                If set to None, all episodes will be loaded for a given task.
            tasks (List[str]): list of task names to load. If None, all tasks will be loaded.
            modalities (List[str]): list of modality names to load. If None, all modalities will be loaded.
                must be a subset of ["rgb", "depth", "seg_instance_id"]
            cameras (List[str]): list of camera names to load. If None, all cameras will be loaded.
                must be a subset of ["left_wrist", "right_wrist", "head"]
            local_only (bool): whether to only use local data (not download from HuggingFace).
                NOTE: set this to False and force_cache_sync to True if you want to force re-syncing the local cache with the remote dataset.
                For more details, please refer to the `force_cache_sync` argument in the base class.
            check_timestamp_sync (bool): whether to check timestamp synchronization between different modalities and the state/action data.
                While it is set to True in the original LeRobotDataset and is set to True here by default, it can be set to False to skip the check for faster loading.
                This will especially save time if you are loading the complete challenge demo dataset.
            chunk_streaming_using_keyframe (bool): whether to use chunk streaming mode for loading the dataset using keyframes.
                When this is enabled, the dataset will pseudo-randomly load data in chunks based on keyframes, allowing for faster access to the data.
                NOTE: As B1K challenge demos has GOP size of 250 frames for efficient storage, it is STRONGLY recommended to set this to True if you don't need true frame-level random access.
                When this is enabled, it is recommended to set shuffle to True for better randomness in chunk selection.
                We also enforce that segmentation instance ID videos can only be loaded in chunk_streaming_using_keyframe mode for faster access.
            shuffle (bool): whether to shuffle the chunks after loading. This ONLY applies in chunk streaming mode. Recommended to be set to True for better randomness in chunk selection.
            seed (int): random seed for shuffling chunks.
            fine_grained_level (int): fine-grained level of orchestrators to use for training.
            train_rgb_type (str): type of rgb to use for training.
            return_seg_instance (bool): whether to return seg instance.
            skill_list (list[str]): ["all", "move_to:0.5"] etc.
        """
        Dataset.__init__(self)
        self.repo_id = repo_id
        self.root = Path(os.path.expanduser(str(root))) if root else HF_LEROBOT_HOME / repo_id
        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        self.tolerance_s = tolerance_s
        self.revision = revision or CODEBASE_VERSION
        self.video_backend = video_backend or get_safe_default_codec()
        self.delta_indices = None
        self.batch_encoding_size = batch_encoding_size
        self.episodes_since_last_encoding = 0
        self.return_seg_instance = return_seg_instance
        self.train_rgb_type = train_rgb_type
        self.skill_list = skill_list

        # Unused attributes
        self.image_writer = None
        self.episode_buffer = None

        self.root.mkdir(exist_ok=True, parents=True)

        # ========== Customizations ==========
        self.seed = seed
        if modalities is None:
            modalities = ["rgb", "depth", "seg_instance_id"]
        if "seg_instance_id" in modalities:
            assert chunk_streaming_using_keyframe, "For the sake of data loading speed, please use chunk_streaming_using_keyframe=True when loading segmentation instance ID videos."
        if "depth" in modalities:
            assert self.video_backend == "pyav", (
                "Depth videos can only be decoded with the 'pyav' backend. "
                "Please set video_backend='pyav' when initializing the dataset."
            )
        if cameras is None:
            cameras = ["head", "left_wrist", "right_wrist"]
        self.task_names = set(tasks) if tasks is not None else set(TASK_NAMES_TO_INDICES.keys())
        self.task_indices = [TASK_NAMES_TO_INDICES[task] for task in self.task_names]
        # Load metadata
        self.meta = BehaviorLerobotDatasetMetadata(
            repo_id=self.repo_id,
            root=self.root,
            revision=self.revision,
            force_cache_sync=force_cache_sync,
            tasks=self.task_names,
            modalities=modalities,
            cameras=cameras,
        )
        # overwrite episode based on task
        all_episodes = load_jsonlines(self.root / EPISODES_PATH)
        # get the episodes grouped by task
        epi_by_task = defaultdict(list)
        for item in all_episodes:
            if item["episode_index"] // 1e4 in self.meta.tasks:
                epi_by_task[item["episode_index"] // 1e4].append(item["episode_index"])
        # sort and cherrypick episodes within each task
        for task_id, ep_indices in epi_by_task.items():
            epi_by_task[task_id] = sorted(ep_indices)
            if episodes is not None:
                epi_by_task[task_id] = [epi_by_task[task_id][i] for i in episodes if i < len(epi_by_task[task_id])]
        # now put episodes back together
        self.episodes = sorted([ep for eps in epi_by_task.values() for ep in eps])
        # handle streaming mode and shuffling of episodes
        self._chunk_streaming_using_keyframe = chunk_streaming_using_keyframe
        if self._chunk_streaming_using_keyframe:
            if not shuffle:
                logger.warning(
                    "chunk_streaming_using_keyframe mode is enabled but shuffle is set to False. This may lead to less randomness in chunk selection."
                )
            self.chunks = self._get_keyframe_chunk_indices()
            # Now, we randomly permute the episodes if shuffle is True
            if shuffle:
                self.current_streaming_chunk_idx = None
                self.current_streaming_frame_idx = None
            else:
                self.current_streaming_chunk_idx = 0
                self.current_streaming_frame_idx = self.chunks[self.current_streaming_chunk_idx][0]
            self.obs_loaders = dict()
            self._should_obs_loaders_reload = True
        # record the positional index of each episode index within self.episodes
        self.episode_data_index_pos = {ep_idx: i for i, ep_idx in enumerate(self.episodes)}
        logger.info(f"Total episodes: {len(self.episodes)}")
        # ====================================

        if self.episodes is not None and self.meta._version >= packaging.version.parse("v2.1"):
            episodes_stats = [self.meta.episodes_stats[ep_idx] for ep_idx in self.episodes]
            self.stats = aggregate_stats(episodes_stats)

        # Load actual data
        try:
            if force_cache_sync:
                raise FileNotFoundError
            if check_files:
                for fpath in self.get_episodes_file_paths():
                    assert (self.root / fpath).is_file(), f"Missing file: {self.root / fpath}"
            self.hf_dataset = self.load_hf_dataset()
        except (AssertionError, FileNotFoundError, NotADirectoryError) as e:
            if local_only:
                raise e
            self.revision = get_safe_version(self.repo_id, self.revision)
            self.download_episodes(download_videos)
            self.hf_dataset = self.load_hf_dataset()

        self.episode_data_index = get_episode_data_index(self.meta.episodes, self.episodes)

        # Check timestamps
        if check_timestamp_sync:
            timestamps = th.stack(self.hf_dataset["timestamp"]).numpy()
            episode_indices = th.stack(self.hf_dataset["episode_index"]).numpy()
            ep_data_index_np = {k: t.numpy() for k, t in self.episode_data_index.items()}
            check_timestamps_sync(timestamps, episode_indices, ep_data_index_np, self.fps, self.tolerance_s)

        # Setup delta_indices
        if self.delta_timestamps is not None:
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

        self.prepare_task(fine_grained_level)
        
        self._obj_name_map = build_object_name_mapping(self.meta.annotations)
        

        self.skill_subtask_sizes = {}
        self.skill_subtask_texts = {}
        _n_skill = 0
        _n_prim_only = 0
        for ep_id, ann in self.meta.annotations.items():
            try:
                has_skill = "skill_annotation" in ann
                has_prim = "primitive_annotation" in ann and len(ann["primitive_annotation"]) > 0

                if not has_skill and not has_prim:
                    continue

                if has_skill:
                    # ── Primary path: skill_annotation + primitive gap-fill ──
                    # （这部分和之前完全一样，只是修复了 obj_name_map 参数）
                    _n_skill += 1
                    skills = ann["skill_annotation"]
                    primitives = ann.get("primitive_annotation", [])

                    skill_spans = []
                    for skill_entry in skills:
                        # frame_dur = skill_entry["frame_duration"]
                        # s = frame_dur[0] if not isinstance(frame_dur[0], list) else frame_dur[0][0]
                        # e = frame_dur[1] if not isinstance(frame_dur[0], list) else frame_dur[-1][1]
                        # while isinstance(s, list):
                        #     s = s[0]
                        # while isinstance(e, list):
                        #     e = e[-1]
                        # s, e = int(s), int(e)
                        s, e = _parse_frame_duration(skill_entry["frame_duration"])
                        text = skill_annotation_to_subtask(skill_entry, self._obj_name_map)
                        skill_spans.append((s, e, text))

                    skill_spans.sort(key=lambda x: x[0])

                    prim_spans = []
                    for prim_entry in primitives:
                        # pf = prim_entry["frame_duration"]
                        # ps = pf[0] if not isinstance(pf[0], list) else pf[0][0]
                        # pe = pf[1] if not isinstance(pf[0], list) else pf[-1][1]
                        # while isinstance(ps, list):
                        #     ps = ps[0]
                        # while isinstance(pe, list):
                        #     pe = pe[-1]
                        # ps, pe = int(ps), int(pe)
                        ps, pe = _parse_frame_duration(prim_entry["frame_duration"])
                        prim_spans.append((ps, pe, prim_entry))

                    end_frames = []
                    subtask_texts = []
                    prev_end = -1

                    for s, e, text in skill_spans:
                        if s > prev_end + 1 and prev_end >= 0:
                            gap_start, gap_end = prev_end + 1, s - 1
                            gap_text = None
                            for ps, pe, prim_entry in prim_spans:
                                if ps <= gap_start and pe >= gap_end:
                                    gap_text = skill_annotation_to_subtask(prim_entry, self._obj_name_map)
                                    break
                            if gap_text is None:
                                gap_text = subtask_texts[-1] if subtask_texts else text
                            end_frames.append(gap_end)
                            subtask_texts.append(gap_text)

                        end_frames.append(e)
                        subtask_texts.append(text)
                        prev_end = e

                else:
                    _n_prim_only += 1
                    primitives = ann["primitive_annotation"]

                    prim_spans = []
                    for prim_entry in primitives:
                        # pf = prim_entry["frame_duration"]
                        # ps = pf[0] if not isinstance(pf[0], list) else pf[0][0]
                        # pe = pf[1] if not isinstance(pf[0], list) else pf[-1][1]
                        # while isinstance(ps, list):
                        #     ps = ps[0]
                        # while isinstance(pe, list):
                        #     pe = pe[-1]
                        # ps, pe = int(ps), int(pe)
                        ps, pe = _parse_frame_duration(prim_entry["frame_duration"])

                        text = skill_annotation_to_subtask(prim_entry, self._obj_name_map)
                        prim_spans.append((ps, pe, text))

                    prim_spans.sort(key=lambda x: x[0])

                    end_frames = []
                    subtask_texts = []
                    for ps, pe, text in prim_spans:
                        end_frames.append(pe)
                        subtask_texts.append(text)

                # ── 两条路径共用：写入 lookup 字典 ──
                if end_frames:
                    self.skill_subtask_sizes[ep_id] = end_frames
                    self.skill_subtask_texts[ep_id] = subtask_texts

            except Exception as e:
                print(f"[warn] {self.repo_id} ep_id={ep_id} failed to build subtask: {e}")

        print(
            f"[info] {self.repo_id} subtask lookup: "
            f"{_n_skill} eps with skill_annotation, "
            f"{_n_prim_only} eps with primitive_annotation only, "
            f"{len(self.skill_subtask_sizes)} eps total in lookup"
        )

        self.omnigibson_mapping = {ep_idx: defaultdict(dict) for ep_idx in self.episodes}

    def prepare_task(self, fine_grained_level: int):
        """set train subtask mode for lerobot dataset"""
        self.fine_grained_level = fine_grained_level

        # calculate the start and end indices of each episode
        self.task_sizes = {}
        try:
            for ep_id, ep_orch in self.meta.orchestrators.items():
                self.task_sizes[ep_id] = [task_info["end_frame"] for task_info in ep_orch[fine_grained_level]]
        except Exception as e:
            print(f"[warn] {self.repo_id} failed to calculate episode subtask cumulate: {e}")

        print(f"prepare task with fine_grained_level {self.fine_grained_level} for {self.root}")

    def get_episodes_file_paths(self) -> list[str]:
        """
        Overwrite the original method to use the episodes indices instead of range(self.meta.total_episodes)
        """
        episodes = self.episodes if self.episodes is not None else list(self.meta.episodes.keys())
        fpaths = [str(self.meta.get_data_file_path(ep_idx)) for ep_idx in episodes]
        # append metainfo and language annotations
        fpaths += [str(self.meta.get_metainfo_path(ep_idx)) for ep_idx in episodes]
        # TODO: add this back once we have all the language annotations
        # fpaths += [str(self.meta.get_annotation_path(ep_idx)) for ep_idx in episodes]
        if len(self.meta.video_keys) > 0:
            video_files = [
                str(self.meta.get_video_file_path(ep_idx, vid_key))
                for vid_key in self.meta.video_keys
                for ep_idx in episodes
            ]
            fpaths += video_files

        return fpaths

    def download_episodes(self, download_videos: bool = True) -> None:
        """
        Overwrite base method to allow more flexible pattern matching.
        Here, we do coarse filtering based on tasks, cameras, and modalities.
        We do this instead of filename patterns to speed up pattern checking and download speed.
        """
        allow_patterns = []
        if set(self.task_indices) != set(TASK_NAMES_TO_INDICES.values()):
            for task in self.task_indices:
                allow_patterns.append(f"**/task-{task:04d}/**")
        if len(self.meta.modalities) != 3:
            for modality in self.meta.modalities:
                if len(self.meta.camera_names) != 3:
                    for camera in self.meta.camera_names:
                        allow_patterns.append(f"**/observation.images.{modality}.{camera}/**")
                else:
                    allow_patterns.append(f"**/observation.images.{modality}.*/**")
        elif len(self.meta.camera_names) != 3:
            for camera in self.meta.camera_names:
                allow_patterns.append(f"**/observation.images.*.{camera}/**")
        ignore_patterns = []
        if not download_videos:
            ignore_patterns.append("videos/")
        if set(self.task_indices) != set(TASK_NAMES_TO_INDICES.values()):
            for task in set(TASK_NAMES_TO_INDICES.values()).difference(self.task_indices):
                ignore_patterns.append(f"**/task-{task:04d}/**")

        allow_patterns = None if allow_patterns == [] else allow_patterns
        ignore_patterns = None if ignore_patterns == [] else ignore_patterns
        self.pull_from_repo(allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)

    def pull_from_repo(
        self,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
    ) -> None:
        """
        Overwrite base class to increase max workers to num of CPUs - 2
        """
        logger.info(f"Pulling dataset {self.repo_id} from HuggingFace hub...")
        snapshot_download(
            self.repo_id,
            repo_type="dataset",
            revision=self.revision,
            local_dir=self.root,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            max_workers=os.cpu_count() - 2,
            local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        )

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        # Calculate num_proc carefully to avoid oversubscribing the system when running with DDP.
        total_cpus = os.cpu_count() or 1
        nproc_per_node = max(1, int(os.environ.get("NPROC_PER_NODE", "1")))
        num_proc = max(1, total_cpus // nproc_per_node)

        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        rank = max(0, int(os.environ.get("RANK", "0")))
        local_rank = max(0, int(os.environ.get("LOCAL_RANK", "0")))
        default_num_proc_cap = "32" if world_size > 1 else "0"
        num_proc_cap = int(os.environ.get("OPENPI_LOAD_DATASET_NUM_PROC_CAP", default_num_proc_cap))
        if num_proc_cap > 0:
            num_proc = min(num_proc, num_proc_cap)

        cache_dir = None
        hf_datasets_cache = os.environ.get("HF_DATASETS_CACHE")
        if hf_datasets_cache:
            cache_root = Path(hf_datasets_cache).expanduser()
            per_rank_cache = world_size > 1 and os.environ.get("OPENPI_HF_DATASETS_CACHE_PER_RANK", "1") == "1"
            if per_rank_cache:
                # Per-node cache dir: all LOCAL_RANKs on the same node share one Arrow cache copy.
                # Different nodes get independent dirs (node0/, node1/, ...) to avoid cross-node
                # filelock races and reduce duplicate Arrow cache copies on NAS.
                local_world_size = max(
                    1,
                    int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC_PER_NODE", "1"))),
                )
                node_rank = rank // local_world_size
                cache_dir_path = cache_root / f"node{node_rank}"
            else:
                cache_dir_path = cache_root
            cache_dir_path.mkdir(parents=True, exist_ok=True)
            cache_dir = str(cache_dir_path)

        logger.info(
            "Loading dataset with %s processes (world_size=%s, rank=%s, local_rank=%s, cache_dir=%s)",
            num_proc,
            world_size,
            rank,
            local_rank,
            cache_dir,
        )

        load_kwargs: dict[str, object] = {"split": "train", "num_proc": num_proc}
        if cache_dir is not None:
            load_kwargs["cache_dir"] = cache_dir

        def _do_load() -> datasets.Dataset:
            max_retries = max(1, int(os.environ.get("OPENPI_HF_LOAD_DATASET_RETRIES", "5")))
            retry_sleep_s = float(os.environ.get("OPENPI_HF_LOAD_DATASET_RETRY_SLEEP_S", "2"))
            for attempt in range(1, max_retries + 1):
                try:
                    if self.episodes is None:
                        path = str(self.root / "data")
                        return load_dataset("parquet", data_dir=path, **load_kwargs)
                    files = [str(self.root / self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes]
                    return load_dataset("parquet", data_files=files, **load_kwargs)
                except FileNotFoundError as exc:
                    # filelock can sporadically raise ENOENT on shared filesystems under contention.
                    lock_race = exc.filename is None and world_size > 1
                    if (not lock_race) or attempt >= max_retries:
                        raise
                    delay = retry_sleep_s * attempt
                    logger.warning(
                        "Transient filelock ENOENT while loading dataset (attempt %s/%s). Retrying in %.1fs.",
                        attempt,
                        max_retries,
                        delay,
                    )
                    time.sleep(delay)

        # Two-phase loading strategy with global barrier in multi-node DDP:
        # 1) LOCAL_RANK=0 on each node builds/validates the node-local Arrow cache and writes
        #    a ready marker file.
        # 2) Global barrier synchronizes all ranks.
        # 3) LOCAL_RANK!=0 loads from the prepared cache.
        #
        # When OPENPI_FORCE_LOAD_CACHE=1 is set, cache building is disallowed. In this mode,
        # an existing ready marker is required; otherwise we fail fast immediately.
        is_distributed = th.distributed.is_available() and th.distributed.is_initialized()
        force_load_cache = os.environ.get("OPENPI_FORCE_LOAD_CACHE", "0") == "1"
        ready_file: Path | None = None
        if cache_dir is not None:
            ready_file = Path(cache_dir) / ".hf_cache_ready"

        if force_load_cache:
            if ready_file is None or not ready_file.exists():
                raise FileNotFoundError(
                    "--force_load_cache is enabled, but no prepared cache marker was found at "
                    f"{ready_file}. Please run an offline cache-prep pass first."
                )
            hf_dataset = _do_load()
        else:
            if local_rank == 0:
                if ready_file is not None and ready_file.exists():
                    ready_file.unlink()
                hf_dataset = _do_load()
                if ready_file is not None:
                    tmp_ready_file = ready_file.with_name(f"{ready_file.name}.{os.getpid()}.tmp")
                    tmp_ready_file.write_text("ready\n")
                    os.replace(tmp_ready_file, ready_file)

            if is_distributed:
                th.distributed.barrier()

            if local_rank != 0:
                hf_dataset = _do_load()

        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def __getitem__(self, idx) -> dict:
        if not self._chunk_streaming_using_keyframe:
            item = super().__getitem__(idx)
            item["task"] = self._get_fine_grained_task(item)
            item["subtask"] = self._get_skill_subtask(item) 
            return item

        # Streaming mode: we will load the episode at the current streaming index, and then increment the index for next call
        # Randomize chunk index on first call
        if self.current_streaming_chunk_idx is None:
            worker_info = get_worker_info()
            worker_id = 0 if worker_info is None else worker_info.id
            num_workers = 1 if worker_info is None else worker_info.num_workers
            # Incorporate DDP rank so that different GPUs process different chunks.
            ddp_rank = int(os.environ.get("RANK", "0"))
            world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
            global_num_workers = max(1, num_workers * world_size)
            global_worker_id = ddp_rank * num_workers + worker_id
            if not hasattr(self, "_active_chunks") or self._active_chunks is None:
                # Use a global worker id across all ranks so chunk ownership is
                # partitioned across GPUs instead of duplicated per-rank.
                indices = list(range(global_worker_id, len(self.chunks), global_num_workers))
                if len(indices) == 0:
                    # Fallback for extreme settings where workers exceed chunk count.
                    indices = list(range(worker_id, len(self.chunks), num_workers))
                worker_chunks = [self.chunks[i] for i in indices]
                rng = np.random.default_rng(self.seed + global_worker_id)
                rng.shuffle(worker_chunks)
                self._active_chunks = worker_chunks
            rng = np.random.default_rng(self.seed + global_worker_id)
            self.current_streaming_chunk_idx = rng.integers(0, len(self._active_chunks)).item()
            self.current_streaming_frame_idx = self._active_chunks[self.current_streaming_chunk_idx][0]
        # Current chunk iterated, move to next chunk
        if self.current_streaming_frame_idx >= self._active_chunks[self.current_streaming_chunk_idx][1]:
            self.current_streaming_chunk_idx += 1
            # All data iterated, restart from beginning
            if self.current_streaming_chunk_idx >= len(self._active_chunks):
                self.current_streaming_chunk_idx = 0
            self.current_streaming_frame_idx = self._active_chunks[self.current_streaming_chunk_idx][0]
            self._should_obs_loaders_reload = True
        item = self.hf_dataset[self.current_streaming_frame_idx]
        item.pop("observation.task_info")
        ep_idx = item["episode_index"].item()

        if self._should_obs_loaders_reload:
            for loader in self.obs_loaders.values():
                loader.close()
            self.obs_loaders = dict()
            # reload video loaders for new episode
            self.current_streaming_episode_idx = ep_idx
            for vid_key in self.meta.video_keys:
                kwargs = {}
                task_id = item["task_index"].item()
                if "seg_instance_id" in vid_key:
                    # load id list
                    with open(
                        self.root / "meta/episodes" / f"task-{task_id:04d}" / f"episode_{ep_idx:08d}.json",
                    ) as f:
                        meta = json.load(f)
                        instance_id_mapping = json.loads(meta["ins_id_mapping"])
                        instance_id_mapping = {int(k): v for k, v in instance_id_mapping.items()}
                        self.omnigibson_mapping[ep_idx]["instance_id_mapping"] = instance_id_mapping
                        self.omnigibson_mapping[ep_idx]["unique_ins_ids"][vid_key.split(".")[-1]] = meta[
                            f"{ROBOT_CAMERA_NAMES['R1Pro'][vid_key.split('.')[-1]]}::unique_ins_ids"
                        ]
                        kwargs["id_list"] = th.tensor(
                            self.omnigibson_mapping[ep_idx]["unique_ins_ids"][vid_key.split(".")[-1]]
                        )
                if "rgb" in vid_key:
                    kwargs["train_rgb_type"] = self.train_rgb_type
                self.obs_loaders[vid_key] = iter(
                    OBS_LOADER_MAP[vid_key.split(".")[2]](
                        data_path=self.root,
                        task_id=task_id,
                        camera_id=vid_key.split(".")[-1],
                        demo_id=f"{ep_idx:08d}",
                        start_idx=self._active_chunks[self.current_streaming_chunk_idx][2],
                        start_idx_is_keyframe=False,
                        batch_size=1,
                        stride=1,
                        **kwargs,
                    )
                )
            self._should_obs_loaders_reload = False

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(self.current_streaming_frame_idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        task_skill = self._get_current_task_skill(item)
        weight = skill_weight(task_skill, self.skill_list)
        if not random.choices([True, False], weights=[weight, 1 - weight])[0]:
            self.current_streaming_frame_idx += 1
            for key in self.meta.video_keys:
                next(self.obs_loaders[key])[0]
            return self.__getitem__(idx)

        # load visual observations
        for key in self.meta.video_keys:
            item[key] = next(self.obs_loaders[key])[0]

            if self.return_seg_instance and "seg_instance_id" in key:
                seg_instance, instance_mapping = instance_id_to_instance(
                    obs=item[key],
                    instance_id_mapping=self.omnigibson_mapping[ep_idx]["instance_id_mapping"],
                    unique_ins_ids=np.array(self.omnigibson_mapping[ep_idx]["unique_ins_ids"][key.split(".")[-1]]),
                )
                instance_mapping = {instance_name: id for id, instance_name in instance_mapping.items()}

                frame_index = round(item["timestamp"].item() * self.fps)
                sub_idx = bisect.bisect_right(self.task_sizes[ep_idx], frame_index, hi=len(self.task_sizes[ep_idx]) - 1)
                skill_annotation = self.meta.annotations[ep_idx]["skill_annotation"]
                relative_obj_names = skill_annotation[sub_idx]["object_id"][0]
                for i, relative_obj_name in enumerate(relative_obj_names):
                    instance_id = instance_mapping[relative_obj_name]
                    seg_instance[seg_instance == instance_id] = -(i + 1)
                seg_instance[seg_instance > 0] = 0
                seg_instance *= -1
                item[key.replace("seg_instance_id", "seg_instance")] = seg_instance

        if self.image_transforms is not None:
            image_keys = self.meta.camera_keys
            for cam in image_keys:
                item[cam] = self.image_transforms(item[cam])

        # Add task as a string
        item["task"] = self._get_fine_grained_task(item)
        item["subtask"] = self._get_skill_subtask(item)
        self.current_streaming_frame_idx += 1

        return item

    def _get_current_task_skill(self, item: dict) -> str:
        ep_idx = item["episode_index"].item()
        frame_index = round(item["timestamp"].item() * self.fps)
        sub_idx = bisect.bisect_right(self.task_sizes[ep_idx], frame_index, hi=len(self.task_sizes[ep_idx]) - 1)
        task_skill = self.meta.orchestrators[ep_idx][1][sub_idx]["task"]
        return task_skill
    
    def _get_skill_subtask(self, item: dict) -> str:
        """
        Look up the current frame's subtask from skill_annotation.
        Returns a human-readable string like "move to radio".
        Falls back to _get_fine_grained_task() if no skill annotation exists.

        Uses the same bisect_right semantics as _get_fine_grained_task().
        """
        ep_idx = item["episode_index"].item()

        if ep_idx not in self.skill_subtask_sizes:
            return self._get_fine_grained_task(item)

        frame_index = round(item["timestamp"].item() * self.fps)
        end_frames = self.skill_subtask_sizes[ep_idx]
        texts = self.skill_subtask_texts[ep_idx]

        sub_idx = bisect.bisect_right(
            end_frames, frame_index, hi=len(end_frames) - 1
        )
        return texts[sub_idx]


    def _get_fine_grained_task(self, item: dict) -> str:
        ep_idx = item["episode_index"].item()
        task_idx = item["task_index"].item()
        frame_index = round(item["timestamp"].item() * self.fps)
        try:
            sub_idx = bisect.bisect_right(self.task_sizes[ep_idx], frame_index, hi=len(self.task_sizes[ep_idx]) - 1)
            task_text = self.meta.orchestrators[ep_idx][self.fine_grained_level][sub_idx]["task"]

        except Exception as e:
            print(f"[warn] {self.repo_id} failed to get subtask {item}: {e}")
            task_text = self.meta.tasks[task_idx]
        return task_text

    def _get_query_indices(self, idx: int, ep_idx: int) -> tuple[dict[str, list[int | bool]]]:
        ep_idx = self.episode_data_index_pos[ep_idx]
        ep_start = self.episode_data_index["from"][ep_idx]
        ep_end = self.episode_data_index["to"][ep_idx]
        query_indices = {
            key: [max(ep_start.item(), min(ep_end.item() - 1, idx + delta)) for delta in delta_idx]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {  # Pad values outside of current episode range
            f"{key}_is_pad": th.BoolTensor(
                [(idx + delta < ep_start.item()) | (idx + delta >= ep_end.item()) for delta in delta_idx]
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, th.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = decode_video_frames(video_path, query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)

        return item

    def _get_keyframe_chunk_indices(self, chunk_size=250) -> list[tuple[int, int, int]]:
        """
        Divide each episode into chunks of data based on GOP of the data (here for B1K, GOP size is 250 frames).
        Args:
            chunk_size (int): size of each chunk in number of frames. Default is 250 for B1K. Should be the GOP size of the video data.
        Returns:
            List of tuples, where each tuple contains (start_index, end_index, local_start_index) for each chunk.
        """
        episode_lengths = {ep_idx: ep_dict["length"] for ep_idx, ep_dict in self.meta.episodes.items()}
        episode_lengths = [episode_lengths[ep_idx] for ep_idx in self.episodes]
        chunks = []
        offset = 0
        for L in episode_lengths:
            local_starts = list(range(0, L, chunk_size))
            local_ends = local_starts[1:] + [L]
            for ls, le in zip(local_starts, local_ends):
                chunks.append((offset + ls, offset + le, ls))
            offset += L
        return chunks


class BehaviorLerobotDatasetMetadata(LeRobotDatasetMetadata):
    """
    BehaviorLerobotDatasetMetadata extends LeRobotDatasetMetadata with the following customizations:
        1. Restricts the set of allowed modalities to {"rgb", "depth", "seg_instance_id"}.
        2. Restricts the set of allowed camera names to those defined in ROBOT_CAMERA_NAMES["R1Pro"].
        3. Provides a filtered view of dataset features, including only those corresponding to the selected modalities and camera names.
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        revision: str | None = None,
        force_cache_sync: bool = False,
        # === Customized arguments for BehaviorLeRobotDataset ===
        tasks: Iterable[str] = None,
        modalities: Iterable[str] = None,
        cameras: Iterable[str] = None,
    ):
        # ========== Customizations ==========
        self.task_name_candidates = set(tasks) if tasks is not None else set(TASK_NAMES_TO_INDICES.keys())
        self.modalities = set(modalities)
        self.camera_names = set(cameras)
        assert self.modalities.issubset(
            {"rgb", "depth", "seg_instance_id"}
        ), f"Modalities must be a subset of ['rgb', 'depth', 'seg_instance_id'], but got {self.modalities}"
        assert self.camera_names.issubset(
            ROBOT_CAMERA_NAMES["R1Pro"]
        ), f"Camera names must be a subset of {ROBOT_CAMERA_NAMES['R1Pro']}, but got {self.camera_names}"
        # ===================================

        self.repo_id = repo_id
        self.revision = revision or CODEBASE_VERSION
        self.root = Path(root) if root is not None else HF_LEROBOT_HOME / repo_id

        try:
            if force_cache_sync:
                raise FileNotFoundError
            self.load_metadata()
        except (FileNotFoundError, NotADirectoryError):
            if is_valid_version(self.revision):
                self.revision = get_safe_version(self.repo_id, self.revision)

            (self.root / "meta").mkdir(exist_ok=True, parents=True)
            self.pull_from_repo(allow_patterns="meta/**", ignore_patterns="meta/episodes/**")
            self.load_metadata()

    def load_metadata(self):
        self.info = load_info(self.root)
        check_version_compatibility(self.repo_id, self._version, CODEBASE_VERSION)
        self.tasks, self.task_to_task_index, self.task_names = self.load_tasks(self.root)
        # filter based on self.task_name_candidates
        valid_task_indices = [idx for idx, name in self.task_names.items() if name in self.task_name_candidates]
        self.task_names = set([self.task_names[idx] for idx in valid_task_indices])
        self.tasks = {idx: self.tasks[idx] for idx in valid_task_indices}
        self.task_to_task_index = {v: k for k, v in self.tasks.items()}

        self.episodes = self.load_episodes(self.root)
        self.annotations = self.load_annotations(self.root)
        self.orchestrators = self.load_orchestrators(self.root)
        if self._version < packaging.version.parse("v2.1"):
            self.stats = self.load_stats(self.root)
            self.episodes_stats = backward_compatible_episodes_stats(self.stats, self.episodes)
        else:
            self.episodes_stats = self.load_episodes_stats(self.root)
            self.stats = aggregate_stats(list(self.episodes_stats.values()))
        logger.info(f"Loaded metadata for {len(self.episodes)} episodes.")

    def load_tasks(self, local_dir: Path) -> tuple[dict, dict]:
        tasks = load_jsonlines(local_dir / TASKS_PATH)
        task_names = {item["task_index"]: item["task_name"] for item in sorted(tasks, key=lambda x: x["task_index"])}
        tasks = {item["task_index"]: item["task"] for item in sorted(tasks, key=lambda x: x["task_index"])}
        task_to_task_index = {task: task_index for task_index, task in tasks.items()}
        return tasks, task_to_task_index, task_names

    def load_episodes(self, local_dir: Path) -> dict:
        episodes = load_jsonlines(local_dir / EPISODES_PATH)
        return {
            item["episode_index"]: item
            for item in sorted(episodes, key=lambda x: x["episode_index"])
            if item["episode_index"] // 1e4 in self.tasks
        }

    def load_stats(self, local_dir: Path) -> dict[str, dict[str, np.ndarray]]:
        if not (local_dir / STATS_PATH).exists():
            return None
        stats = load_json(local_dir / STATS_PATH)
        return cast_stats_to_numpy(stats)

    def load_episodes_stats(self, local_dir: Path) -> dict:
        episodes_stats = load_jsonlines(local_dir / EPISODES_STATS_PATH)
        return {
            item["episode_index"]: cast_stats_to_numpy(item["stats"])
            for item in sorted(episodes_stats, key=lambda x: x["episode_index"])
            if item["episode_index"] in self.episodes
        }

    def load_annotations(self, local_dir: Path) -> dict:
        annotations = local_dir / ANNOTATIONS_PATH
        task_list = [task_id for task_id in annotations.iterdir() if task_id.is_dir()]
        return {
            int(episode.stem[8:]): load_json(episode)
            for task_id in task_list
            if int(task_id.name[5:]) in self.tasks
            for episode in sorted(task_id.iterdir())
        }

    def load_orchestrators(self, local_dir: Path) -> dict:
        orchestrators_path = local_dir / ORCHESTRATORS_PATH
        orchestrators = {
            episode_key: load_orchestrators_data(episode_data["tasks"][0], episode_data["length"])
            for episode_key, episode_data in sorted(self.episodes.items())
        }
        if orchestrators_path.exists():
            for task in self.tasks:
                if (orchestrators_path / f"task-{task:04d}").exists():
                    orchestrators.update(
                        {
                            int(episode.stem[8:]): load_orchestrators_data(
                                episode, self.episodes[int(episode.stem[8:])]["length"]
                            )
                            for episode in sorted((orchestrators_path / f"task-{task:04d}").iterdir())
                        }
                    )
        return orchestrators

    def get_annotation_path(self, ep_index: int) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.annotation_path.format(episode_chunk=ep_chunk, episode_index=ep_index)
        return Path(fpath)

    def get_metainfo_path(self, ep_index: int) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.metainfo_path.format(episode_chunk=ep_chunk, episode_index=ep_index)
        return Path(fpath)

    @property
    def annotation_path(self) -> str | None:
        """Formattable string for the annotation files."""
        return self.info["annotation_path"]

    @property
    def metainfo_path(self) -> str | None:
        """Formattable string for the metainfo files."""
        return self.info["metainfo_path"]

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        features = dict()
        # pop not required features
        for name in self.info["features"].keys():
            if (
                name.startswith("observation.images.")
                and name.split(".")[-1] in self.camera_names
                and name.split(".")[-2] in self.modalities
            ):
                features[name] = self.info["features"][name]
        return features


def load_orchestrators_data(episode_path_or_level_0_task, episode_len):
    output_data = defaultdict(list)
    if type(episode_path_or_level_0_task) == str:
        for i in range(4):
            output_data[i] = [
                {
                    "task": episode_path_or_level_0_task,
                    "start_frame": 0,
                    "end_frame": episode_len - 1,
                }
            ]
        return output_data
    episode_path = episode_path_or_level_0_task
    task_annotated_data = load_json(episode_path / "task_annotated.json")
    level_0_task = task_annotated_data["cot_task_description"]
    output_data[0].append(
        {
            "task": level_0_task,
            "start_frame": 0,
            "end_frame": episode_len - 1,
        }
    )
    try:
        num_level1_tasks = len(task_annotated_data["cot_subtask_description_list"])
        for i in range(num_level1_tasks):
            subtask_data = load_json(episode_path / f"subtask_{i}_annotated.json")
            subtask = subtask_data["cot_subtask_description"]
            start_frame, end_frame = subtask_data["start_frame"], subtask_data["end_frame"] - 1
            skill = subtask_data["skill_description"]
            output_data[1].append(
                {
                    "task": skill,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                }
            )
            output_data[2].append(
                {
                    "task": subtask,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                }
            )
            for event_data_path in sorted(episode_path.glob(f"event_{i}_*_annotated.json")):
                event_data = load_json(event_data_path)
                event_task = event_data["subtask_answer_detailed"]
                start_frame, end_frame = event_data["start_frame"], event_data["end_frame"] - 1
                output_data[3].append(
                    {
                        "task": event_task,
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                    }
                )
    except Exception as e:
        print(f"[warn] {episode_path} failed to load orchestrators data: {e}, falling back to default task.")
        for i in range(len(output_data)):
            output_data[i] = output_data[0]
    return output_data


def skill_weight(cur_skill, skill_list: list[str]) -> float:
    if "all" in skill_list:
        skill_list = [skill for skill in skill_list if skill != "all"]
        for skill_item in skill_list:
            skill, weight = skill_item.split(":")
            if skill == cur_skill:
                return float(weight)
        return 1.0
    for skill_item in skill_list:
        skill, weight = skill_item.split(":")
        if skill == cur_skill:
            return float(weight)
    return 0.0


class MultiBehaviorLeRobotDataset:
    def __init__(self, datasets: list[BehaviorLeRobotDataset], sample_weights: list[float] | None = None):
        if sample_weights is None:
            sample_weights = [1.0 / len(datasets)] * len(datasets)
        assert len(datasets) == len(sample_weights), "Length of datasets and sample weights must be the same"
        if sum(sample_weights) != 1.0:
            sample_weights = [weight / sum(sample_weights) for weight in sample_weights]

        self.datasets = datasets
        self.sample_weights = sample_weights

    def __len__(self):
        return max(len(dataset) for dataset in self.datasets)

    def __getitem__(self, idx):
        index = np.random.choice(range(len(self.datasets)), p=self.sample_weights)
        return self.datasets[index][idx]

# Master mapping: skill_description -> (verb, [preposition_list])
_SKILL_PARSE_MAP = {
    # Skills WITH preposition(s)
    "pick up from":       ("pick up",  ["from"]),
    "place on":           ("place",    ["on"]),
    "place in":           ("place",    ["in"]),
    "place under":        ("place",    ["under"]),
    "place on next to":   ("place",    ["on", "next to"]),
    "place in next to":   ("place",    ["in", "next to"]),
    "push to":            ("push",     ["to"]),
    "sweep off":          ("sweep",    ["off"]),
    # Skills WITHOUT preposition
    "move to":            ("move to",         []),
    "press":              ("press",           []),
    "attach":             ("attach",          []),
    "chop":               ("chop",            []),
    "close door":         ("close door",      []),
    "close drawer":       ("close drawer",    []),
    "close lid":          ("close lid",       []),
    "hand over":          ("hand over",       []),
    "hang":               ("hang",            []),
    "hold":               ("hold",            []),
    "ignite":             ("ignite",          []),
    "insert":             ("insert",          []),
    "open door":          ("open door",       []),
    "open drawer":        ("open drawer",     []),
    "open lid":           ("open lid",        []),
    "pour":               ("pour",            []),
    "pull tray":          ("pull tray",       []),
    "push tray":          ("push tray",       []),
    "release":            ("release",         []),
    "spray":              ("spray",           []),
    "sweep surface":      ("sweep surface",   []),
    "tip over":           ("tip over",        []),
    "turn off switch":    ("turn off switch", []),
    "turn on switch":     ("turn on switch",  []),
    "turn to":            ("turn to",         []),
    "wipe hard":          ("wipe hard",       []),
}

def _clean_object_name(raw_id: str) -> str:
    """
    只去掉末尾的数字后缀，下划线转空格
    Examples:
        "radio_89"              → "radio"
        "coffee_table_koagbh_0" → "coffee table koagbh"
        "fridge_aqvwkq_0"       → "fridge aqvwkq"
        "hinged_jar_nxczbw_0"   → "hinged jar nxczbw"
        "trash_can_14"          → "trash can"
    """
    # 反复去掉末尾的 _数字
    name = re.sub(r"(_\d+)+$", "", raw_id)
    return name.replace("_", " ")


def build_object_name_mapping(annotations: dict) -> dict:
    """
    扫描所有 annotations, 构建 object_id -> clean_name 映射
    """
    raw_ids = set()
    for _ep_id, ann in annotations.items():
        for skill_entry in ann.get("skill_annotation", []):
            for obj_list in skill_entry.get("object_id", []):
                # obj_list 可能是 ["radio_89", "table_0"] 或更深的嵌套
                if isinstance(obj_list, str):
                    raw_ids.add(obj_list)
                elif isinstance(obj_list, list):
                    for item in obj_list:
                        if isinstance(item, str):
                            raw_ids.add(item)
                        elif isinstance(item, list):
                            raw_ids.update(s for s in item if isinstance(s, str))
            for obj_id in skill_entry.get("manipulating_object_id", []):
                if isinstance(obj_id, str):
                    raw_ids.add(obj_id)
                elif isinstance(obj_id, list):
                    raw_ids.update(s for s in obj_id if isinstance(s, str))
    return {raw_id: _clean_object_name(raw_id) for raw_id in raw_ids}

def _parse_frame_duration(frame_dur) -> tuple[int, int]:
    """Parse frame_duration in all known formats from BEHAVIOR-1K annotations.

    Handles:
    - int/float            : 100           → (0, 100)
    - [start, end]         : [0, 649]      → (0, 649)
    - [[s1,e1], [s2,e2]]  : [[0,50],[50,100]] → (0, 100)
    - [[s1,e1], end_int]   : [[8091,8539], 10420] → (8091, 10420)  ← mixed format
    - [start_int, [s2,e2]] : [100, [200,300]]     → (100, 300)     ← mixed format
    """
    # Bare scalar
    if isinstance(frame_dur, (int, float)):
        return 0, int(frame_dur)

    # Extract start from first element
    first = frame_dur[0]
    if isinstance(first, (list, tuple)):
        s = first[0]
    else:
        s = first

    # Extract end from last element
    last = frame_dur[-1]
    if isinstance(last, (list, tuple)):
        e = last[-1]
    else:
        e = last

    # Unwrap any remaining nesting
    while isinstance(s, (list, tuple)):
        s = s[0]
    while isinstance(e, (list, tuple)):
        e = e[-1]

    return int(s), int(e)

def skill_annotation_to_subtask(skill_entry: dict, obj_name_map: dict) -> str:
    """Convert a single skill_annotation entry to a subtask text string."""

    def _as_list(val):
        """Ensure val is a list. Bare int/float/str -> [val], None -> []."""
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return list(val)
        return [val]

    skill_desc_list = _as_list(skill_entry.get("skill_description"))
    prim_desc_list = _as_list(skill_entry.get("primitive_description"))

    if skill_desc_list and isinstance(skill_desc_list[0], str):
        skill_desc = skill_desc_list[0].strip()
    elif prim_desc_list and isinstance(prim_desc_list[0], str):
        skill_desc = prim_desc_list[0].strip()
    else:
        return "unknown"

    # 安全提取 object_id（处理嵌套列表、裸 int 等）
    raw_obj_list = _as_list(skill_entry.get("object_id"))
    if raw_obj_list and isinstance(raw_obj_list[0], list):
        raw_objects = raw_obj_list[0]
    else:
        raw_objects = raw_obj_list

    manipulating = _as_list(skill_entry.get("manipulating_object_id"))
    memory_prefix = _as_list(skill_entry.get("memory_prefix"))

    def _clean(raw_id):
        return obj_name_map.get(raw_id, _clean_object_name(raw_id))

    clean_objects = [_clean(obj) for obj in raw_objects if isinstance(obj, str)]
    clean_manipulating = _clean(manipulating[0]) if manipulating and isinstance(manipulating[0], str) else None

    if not clean_objects:
        return skill_desc

    if skill_desc in _SKILL_PARSE_MAP:
        verb, preps = _SKILL_PARSE_MAP[skill_desc]
    else:
        return f"{skill_desc} {' '.join(clean_objects)}"

    if not preps:
        return f"{verb} {' '.join(clean_objects)}"

    # 有介词：拆分主物体和目标物体
    if clean_manipulating:
        main_obj = clean_manipulating
        remaining = [c for r, c in zip(raw_objects, clean_objects)
                     if r != manipulating[0]]
        if len(remaining) == len(clean_objects):
            remaining = clean_objects[1:]
    else:
        main_obj = clean_objects[0]
        remaining = clean_objects[1:]

    prefix_str = f" {memory_prefix[0]}" if memory_prefix and isinstance(memory_prefix[0], str) else ""

    parts = [f"{verb} {main_obj}{prefix_str}"]
    for i, prep in enumerate(preps):
        if i < len(remaining):
            parts.append(f"{prep} {remaining[i]}")
        else:
            parts.append(prep)

    return " ".join(parts)