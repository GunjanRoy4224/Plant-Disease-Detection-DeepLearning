from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from config import CFG
from transforms import get_transforms

PATH_COL = {"color":"color_path", "grayscale":"grayscale_path", "segmented":"segmented_path"}

def find_split_file(split: str) -> Path:
    if split not in CFG.SPLIT_FILES:
        raise ValueError(f"split must be one of {tuple(CFG.SPLIT_FILES)}")
    target = CFG.SPLIT_FILES[split]
    # Check only the documented locations; do not recursively scan image folders.
    for target_name in (target, "experiment_split_manifest.csv"):
        for folder in (CFG.SPLITS_DIR, CFG.DATA_DIR, CFG.ROOT):
            if folder.exists():
                for candidate in folder.glob("*.csv"):
                    if candidate.name.lower() == target_name.lower():
                        return candidate
    raise FileNotFoundError(
        f"Could not find '{target}'. Place it in {CFG.SPLITS_DIR} or the project root."
    )

def _resolve_path(raw, rep, class_name, filename):
    raw = str(raw) if pd.notna(raw) else ""
    p = Path(raw)
    if p.is_file(): return p
    # Absolute Windows paths stored in CSV may be from a different drive/root.
    name = str(filename) if pd.notna(filename) and str(filename) else p.name
    for base in (CFG.DATA_DIR / rep / class_name / name,
                 CFG.DATA_DIR / "original" / rep / class_name / name,
                 CFG.ROOT / "data" / rep / class_name / name):
        if base.is_file(): return base
    raise FileNotFoundError(f"Image missing for {rep}: CSV path={raw!r}; tried filename={name!r}")

class PlantVillageDataset(Dataset):
    def __init__(self, frame, representation, train=False):
        self.df = frame.reset_index(drop=True)
        self.rep = representation.lower()
        if self.rep not in PATH_COL: raise ValueError(f"Unknown representation: {representation}")
        self.path_col = PATH_COL[self.rep]
        self.filename_col = f"{self.rep}_filename"
        required = {"class_name", "partition"}
        missing = required - set(self.df.columns)
        if missing: raise ValueError(f"Split CSV missing columns: {sorted(missing)}")
        if self.path_col not in self.df.columns and self.filename_col not in self.df.columns:
            raise ValueError(f"Split CSV must contain {self.path_col!r} or {self.filename_col!r}.")
        self.transform = get_transforms(self.rep, train)
        self.class_to_idx = CFG.CLASS_TO_IDX
        unknown = sorted(set(self.df.class_name) - set(self.class_to_idx))
        if unknown: raise ValueError(f"Unknown class names in CSV: {unknown}")

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row.get(self.filename_col, "")
        raw_path = row.get(self.path_col, "")
        path = _resolve_path(raw_path, self.rep, row["class_name"], filename)
        with Image.open(path) as im:
            image = im.convert("RGB")
        image = self.transform(image)
        label = self.class_to_idx[row["class_name"]]
        return image, label, str(row.get("image_id", path.name))

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed); random.seed(worker_seed)

def load_split(split, representation):
    path = find_split_file(split)
    df = pd.read_csv(path)
    if "partition" not in df.columns and f"partition_{split}" in df.columns:
        df["partition"] = df[f"partition_{split}"]
    if not {"partition","class_name","leaf_group_id"}.issubset(df.columns):
        raise ValueError("Split CSV must contain partition, class_name and leaf_group_id.")
    if not set(df.partition.dropna().unique()).issubset({"train","val","test"}):
        raise ValueError("Unexpected partition values in split CSV.")
    # Fail early if group leakage exists; do not modify the supplied split.
    group_sets = [set(df.loc[df.partition == p, "leaf_group_id"].astype(str)) for p in ("train","val","test")]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError("Leaf-group leakage detected in the supplied split CSV.")
    datasets = {p: PlantVillageDataset(df[df.partition == p], representation, p == "train")
                for p in ("train","val","test")}
    return datasets, path

def make_loaders(datasets, batch_size=None, workers=None):
    batch_size = batch_size or CFG.BATCH_SIZE
    workers = CFG.NUM_WORKERS if workers is None else workers
    generator = torch.Generator().manual_seed(CFG.SEED)
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=(CFG.DEVICE=="cuda"),
                  worker_init_fn=seed_worker, generator=generator)
    if workers > 0:
        common.update(persistent_workers=True, prefetch_factor=CFG.PREFETCH_FACTOR)
    return {p: DataLoader(ds, shuffle=(p=="train"), **common) for p,ds in datasets.items()}
