import json
from pathlib import Path

# 你的数据集根目录
ROOT = Path("/mnt/bn/robot-mllm-data-lf-3/mlx/users/chenjunting/data/2025-challenge-demos/")
ANN_DIR = ROOT / "annotations"

# 选一个报错的 ep_id（200030 是新出现的，360010 是老的）
for test_ep_id in [200030, 360010]:
    # 根据 ep_id 找到 task 文件夹
    task_id = test_ep_id // 10000  # 200030 → task 20, 360010 → task 36
    ann_path = ANN_DIR / f"task-{task_id:04d}" / f"episode_{test_ep_id:08d}.json"
    
    if not ann_path.exists():
        # 也试试直接遍历
        for task_dir in sorted(ANN_DIR.iterdir()):
            p = task_dir / f"episode_{test_ep_id:08d}.json"
            if p.exists():
                ann_path = p
                break
    
    if not ann_path.exists():
        print(f"[skip] Cannot find annotation for ep_id={test_ep_id}")
        continue
    
    print(f"\n{'='*60}")
    print(f"ep_id={test_ep_id}  path={ann_path}")
    print(f"{'='*60}")
    
    with open(ann_path) as f:
        ann = json.load(f)
    
    # 打印顶层 keys
    print(f"Top-level keys: {list(ann.keys())}")
    
    # 检查 skill_annotation
    if "skill_annotation" in ann:
        sa = ann["skill_annotation"]
        print(f"\nskill_annotation type: {type(sa).__name__}, len={len(sa) if isinstance(sa, list) else 'N/A'}")
        if isinstance(sa, list):
            for i, entry in enumerate(sa[:5]):  # 只打印前5个
                print(f"  [{i}] type={type(entry).__name__}")
                if isinstance(entry, dict):
                    print(f"      keys={list(entry.keys())}")
                    fd = entry.get("frame_duration")
                    print(f"      frame_duration type={type(fd).__name__}, value={fd}")
                else:
                    print(f"      RAW VALUE = {repr(entry)}")
        else:
            print(f"  RAW VALUE = {repr(sa)[:500]}")
    
    # 检查 primitive_annotation
    if "primitive_annotation" in ann:
        pa = ann["primitive_annotation"]
        print(f"\nprimitive_annotation type: {type(pa).__name__}, len={len(pa) if isinstance(pa, list) else 'N/A'}")
        if isinstance(pa, list):
            for i, entry in enumerate(pa[:5]):
                print(f"  [{i}] type={type(entry).__name__}")
                if isinstance(entry, dict):
                    print(f"      keys={list(entry.keys())}")
                    fd = entry.get("frame_duration")
                    print(f"      frame_duration type={type(fd).__name__}, value={fd}")
                else:
                    print(f"      RAW VALUE = {repr(entry)}")
        else:
            print(f"  RAW VALUE = {repr(pa)[:500]}")
    
    print()