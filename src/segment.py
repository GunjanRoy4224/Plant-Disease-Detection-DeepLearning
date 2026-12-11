import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import CFG

EXCLUDED_SLIDE_IDS = {"plantdoc_2083"}


def is_valid_external_image(rgb: np.ndarray, image_id: str) -> tuple[bool, str]:
    """Filter out known non-leaf slides, monochrome scans, and tiny thumbnails."""
    if image_id in EXCLUDED_SLIDE_IDS:
        return False, "text_slide"
    h, w, _ = rgb.shape
    if h < 100 or w < 100:
        return False, f"too_small_{w}x{h}"
    chroma = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())
    if chroma < 6.0:
        return False, f"monochrome_chroma_{chroma:.2f}"
    return True, "ok"


def trim_caption_and_borders(rgb: np.ndarray) -> np.ndarray:
    """
    Aggressively trim top/bottom caption/watermark bars and outer white/black borders
    using foreground bounding-box detection.
    """
    h, w, _ = rgb.shape
    if h < 40 or w < 40:
        return rgb

    # 1. Identify near-white / off-white and near-black background pixels
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    is_white = (min_c >= 220) & ((max_c - min_c) <= 22)
    is_black = max_c <= 24
    is_bg = is_white | is_black

    # 2. Trim top/bottom caption or stock-footer bars (<=16% top, <=18% bottom)
    # A row belongs to a caption/footer bar if >=70% of it is uniform white/black/solid
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    row_bg_frac = is_bg.mean(axis=1)
    row_std = np.std(gray, axis=1)
    banner_row = (row_bg_frac >= 0.70) | (row_std < 14.0)

    top = 0
    max_top = int(h * 0.16)
    if banner_row[:max_top].mean() >= 0.45:
        idx = max_top - 1
        while idx >= 0 and not banner_row[idx]:
            idx -= 1
        while idx < max_top and banner_row[idx]:
            idx += 1
        if 0 < idx <= max_top:
            top = idx

    bot = h
    max_bot = int(h * 0.18)
    if banner_row[h - max_bot :].mean() >= 0.45:
        rel = np.where(banner_row[h - max_bot :])[0]
        if len(rel) > 0:
            cand = (h - max_bot) + int(rel[0])
            if (h - cand) <= max_bot:
                bot = cand

    if bot - top >= int(h * 0.50):
        rgb = rgb[top:bot, :]
        is_bg = is_bg[top:bot, :]
        h, w, _ = rgb.shape

    # 3. Bounding-box crop of non-white/non-black foreground (removes side/top/bottom margins)
    fg = ~is_bg
    # Require >=3% foreground pixels in a row/col to ignore thin watermark text/lines
    row_fg = fg.mean(axis=1) >= 0.03
    col_fg = fg.mean(axis=0) >= 0.03
    ys = np.where(row_fg)[0]
    xs = np.where(col_fg)[0]
    if len(ys) > 0 and len(xs) > 0:
        pad_y = max(2, int(h * 0.02))
        pad_x = max(2, int(w * 0.02))
        r0 = max(0, int(ys[0]) - pad_y)
        r1 = min(h, int(ys[-1]) + 1 + pad_y)
        c0 = max(0, int(xs[0]) - pad_x)
        c1 = min(w, int(xs[-1]) + 1 + pad_x)
        if (r1 - r0) >= int(h * 0.35) and (c1 - c0) >= int(w * 0.35):
            rgb = rgb[r0:r1, c0:c1]

    return rgb


def clean_and_resize(rgb: np.ndarray, size: tuple = CFG.IMAGE_SIZE) -> np.ndarray:
    """Crop captions/borders and resize bilinearly to target resolution."""
    cropped = trim_caption_and_borders(rgb)
    return cv2.resize(cropped, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def segment_leaf_grabcut(rgb: np.ndarray) -> np.ndarray:
    """
    Segment leaf foreground using Lab+HSV color priors refined by OpenCV GrabCut,
    zeroing background pixels to (0, 0, 0).
    """
    h, w, _ = rgb.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Definite background: pure white/off-white, pure black, or blue sky
    r, g, bl = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), bl)
    min_c = np.minimum(np.minimum(r, g), bl)
    white_bg = (min_c >= 222) & ((max_c - min_c) <= 22)
    black_bg = max_c <= 20
    sky_bg = (H >= 90) & (H <= 135) & (a >= 122) & (b < 128)
    def_bg = white_bg | black_bg | sky_bg

    # Plant-tissue color prior in Lab + HSV (tighter b>=136 to avoid soil/neutral bg)
    non_neutral = (S >= 24) & (V >= 22) & (L >= 18) & (L <= 246)
    green_leaf = a < 126
    lesion_leaf = (b >= 136) & (S >= 30)
    color_fg = non_neutral & (green_leaf | lesion_leaf) & (~def_bg)

    # Center prior: leaves are predominantly near the center of cropped PlantDoc frames
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    center_ell = (((yy - cy) / (0.42 * h)) ** 2 + ((xx - cx) / (0.42 * w)) ** 2) <= 1.0

    # Build GrabCut mask
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[color_fg] = cv2.GC_PR_FGD
    gc_mask[color_fg & center_ell] = cv2.GC_FGD
    gc_mask[def_bg] = cv2.GC_BGD

    # Ensure GrabCut has both foreground and background seeds
    has_fg = (gc_mask == cv2.GC_FGD).sum() >= 50 or (gc_mask == cv2.GC_PR_FGD).sum() >= 100
    has_bg = (gc_mask == cv2.GC_BGD).sum() >= 50 or (gc_mask == cv2.GC_PR_BGD).sum() >= 100

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        if has_fg and has_bg:
            cv2.grabCut(rgb, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        else:
            rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
            cv2.grabCut(rgb, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg_bin = (color_fg.astype(np.uint8)) * 255

    # Exclude definite white/black borders even if GrabCut bled into them
    fg_bin[white_bg | black_bg] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k3, iterations=1)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k5, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = areas.max()
        keep = np.zeros_like(fg_bin)
        for comp_idx, area in enumerate(areas, start=1):
            if area >= max(120, 0.15 * max_area):
                keep[labels == comp_idx] = 255
        fg_bin = keep

    # Safety fallback if mask is too small (<3%)
    if (fg_bin > 0).mean() < 0.03:
        fallback = (~def_bg) & (V >= 20)
        fg_bin = cv2.morphologyEx((fallback.astype(np.uint8)) * 255, cv2.MORPH_CLOSE, k5, iterations=1)

    out = np.zeros_like(rgb)
    fg_bool = fg_bin > 0
    out[fg_bool] = rgb[fg_bool]
    return out


def process_manifest(manifest_path: Path, ext_dir: Path, limit: int = 0) -> Path:
    df = pd.read_csv(manifest_path)
    if limit > 0:
        df = df.head(limit).copy()

    cleaned_root = ext_dir / "color_cleaned"
    seg_root = ext_dir / "segmented"
    cleaned_paths, seg_paths, valid_flags, skip_reasons = [], [], [], []

    for _, row in df.iterrows():
        src = Path(row["color_path"])
        bgr = cv2.imread(str(src))
        if bgr is None:
            raise FileNotFoundError(f"Failed to read {src}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        ok, reason = is_valid_external_image(rgb, str(row["image_id"]))
        valid_flags.append(ok)
        skip_reasons.append(reason)

        if not ok:
            cleaned_paths.append("")
            seg_paths.append("")
            continue

        cleaned = clean_and_resize(rgb, CFG.IMAGE_SIZE)
        segmented = segment_leaf_grabcut(cleaned)

        cls_name = row["class_name"]
        fname = row["color_filename"]

        c_out = cleaned_root / cls_name / fname
        s_out = seg_root / cls_name / fname
        c_out.parent.mkdir(parents=True, exist_ok=True)
        s_out.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(c_out), cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(s_out), cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR))

        cleaned_paths.append(str(c_out))
        seg_paths.append(str(s_out))

    df["valid_for_eval"] = valid_flags
    df["filter_reason"] = skip_reasons
    df["color_cleaned_path"] = cleaned_paths
    df["segmented_path"] = seg_paths
    df.to_csv(manifest_path, index=False)
    return manifest_path


def main():
    p = argparse.ArgumentParser(description="Clean/crop and Lab+HSV+GrabCut segment external leaf images.")
    p.add_argument(
        "--manifest",
        type=Path,
        default=CFG.DATA_DIR / "external" / "plantdoc_manifest.csv",
    )
    p.add_argument("--ext-dir", type=Path, default=CFG.DATA_DIR / "external")
    p.add_argument("--limit", type=int, default=0, help="Process only first N images (0 = all).")
    args = p.parse_args()

    out = process_manifest(args.manifest, args.ext_dir, args.limit)
    df = pd.read_csv(out)
    valid_n = int(df["valid_for_eval"].sum())
    print(f"Processed {len(df)} rows ({valid_n} valid, {len(df) - valid_n} filtered): {out}")


if __name__ == "__main__":
    main()
