"""Transfer a rectified stereo detection to a polar imaging sonar frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def disparity(left, right, max_disparity, radius=3):
    """Winner-takes-all block matching with a simple uniqueness check."""
    height, width = left.shape
    if left.shape != right.shape or not 1 <= max_disparity < width - 2 * radius:
        raise ValueError("Incompatible stereo dimensions or disparity search range")
    left, right = left.astype(np.int32), right.astype(np.int32)
    best = np.full(left.shape, np.inf)
    second = best.copy()
    result = np.zeros(left.shape, dtype=np.float32)
    size = 2 * radius + 1
    for shift in range(max_disparity + 1):
        diff = np.abs(left[:, shift:] - right[:, :width - shift])
        integral = np.pad(diff, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        cost = (integral[size:, size:] - integral[:-size, size:]
                - integral[size:, :-size] + integral[:-size, :-size])
        region = np.s_[radius:height - radius, shift + radius:width - radius]
        better = cost < best[region]
        second[region] = np.where(better, best[region], np.minimum(second[region], cost))
        best[region] = np.minimum(best[region], cost)
        result[region][better] = shift
    result[~(np.isfinite(second) & (second > 1.1 * best) & (result > 0))] = np.nan
    return result


def project(disp, selected, cfg):
    """Back-project camera pixels and rasterize their sonar range/azimuth."""
    y, x = np.nonzero(selected)
    z = cfg["fx"] * cfg["baseline_m"] / disp[y, x]
    xyz = np.column_stack(((x - cfg["cx"]) * z / cfg["fx"],
                           (y - cfg["cy"]) * z / cfg["fy"], z))
    transform = np.asarray(cfg["sonar_from_left"])
    sx, sy, sz = (xyz @ transform[:3, :3].T + transform[:3, 3]).T
    distance = np.sqrt(sx**2 + sy**2 + sz**2)
    azimuth = np.degrees(np.arctan2(sx, sz))
    elevation = np.degrees(np.arctan2(sy, np.hypot(sx, sz)))
    r0, r1 = cfg["range_m"]
    a0, a1 = cfg["azimuth_deg"]
    e0, e1 = cfg["elevation_deg"]
    rows, cols = cfg["sonar_shape"]
    row = np.floor((distance - r0) * rows / (r1 - r0)).astype(int)
    col = np.floor((azimuth - a0) * cols / (a1 - a0)).astype(int)
    visible = ((sz > 0) & (elevation >= e0) & (elevation <= e1)
               & (row >= 0) & (row < rows) & (col >= 0) & (col < cols))
    mask = np.zeros((rows, cols), dtype=bool)
    mask[row[visible], col[visible]] = True
    return mask


def demo():
    rng = np.random.default_rng(12)
    # Render a textured wall and a calibration panel at two depths.
    y, x = np.indices((144, 245))
    wall = (112 + 13 * np.sin(x / 9 + y / 11)
            + 10 * np.cos(x / 4 - y / 7) + 8 * np.sin(y / 3))
    wall[(y % 24 < 2) | ((x + 17 * (y // 24 % 2)) % 34 < 2)] -= 28
    wall = wall.astype(np.uint8)
    left, right = wall[:, :240].copy(), wall[:, 5:].copy()

    left[46:98, 96:148] = 190
    right[46:98, 78:130] = 190
    truth = np.zeros(left.shape, dtype=bool)
    truth[46:98, 96:148] = True
    cfg = dict(fx=180, fy=180, cx=119.5, cy=71.5, baseline_m=0.2,
               sonar_from_left=[[1, 0, 0, 0.12], [0, 1, 0, 0],
                                [0, 0, 1, 0.08], [0, 0, 0, 1]],
               range_m=[0.5, 8], azimuth_deg=[-40, 40],
               elevation_deg=[-15, 15], sonar_shape=[256, 256])
    expected = project(np.full(left.shape, 18.0), truth, cfg)
    sonar = rng.integers(10, 45, expected.shape, dtype=np.uint8)
    sonar[expected] = 175
    return left, right, sonar, cfg, truth, expected


def save(path, array):
    Image.fromarray(array).save(path)


def iou(prediction, reference):
    union = np.count_nonzero(prediction | reference)
    return float(np.count_nonzero(prediction & reference) / union) if union else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--sonar", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--min-disparity", type=float, default=12)
    parser.add_argument("--max-disparity", type=int, default=32)
    args = parser.parse_args()
    inputs = (args.left, args.right, args.sonar, args.calibration)
    if any(inputs) and not all(inputs):
        parser.error("Provide all four input files or none for the synthetic demo")
    if not 0 < args.min_disparity <= args.max_disparity:
        parser.error("Require 0 < min-disparity <= max-disparity")
    if all(inputs):
        left, right, sonar = [np.array(Image.open(path).convert("L")) for path in inputs[:3]]
        cfg = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
    else:
        left, right, sonar, cfg, truth, expected = demo()
    if tuple(cfg["sonar_shape"]) != sonar.shape:
        parser.error("Sonar image dimensions must match sonar_shape")
    disp = disparity(left, right, args.max_disparity)
    detected = np.isfinite(disp) & (disp >= args.min_disparity)
    mask = project(disp, detected, cfg)
    overlay = np.repeat(sonar[:, :, None], 3, axis=2)
    overlay[mask] = [255, 85, 55]
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "disparity_px.npy", disp)
    save(args.out / "disparity.png",
         np.round(np.nan_to_num(disp) * 255 / args.max_disparity).astype(np.uint8))
    save(args.out / "stereo_mask.png", detected.astype(np.uint8) * 255)
    save(args.out / "sonar_mask.png", mask.astype(np.uint8) * 255)
    save(args.out / "sonar_overlay.png", overlay)
    if not any(inputs):
        reference_disparity = np.where(truth, 18, 5)
        save(args.out / "disparity_reference.png",
             np.round(reference_disparity * 255 / max(18, args.max_disparity)).astype(np.uint8))
        for name, image in (("left", left), ("right", right), ("sonar", sonar),
                            ("sonar_reference", expected.astype(np.uint8) * 255)):
            save(args.out / (name + ".png"), image)
        (args.out / "calibration.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"Synthetic IoU: stereo={iou(detected, truth):.3f}, sonar={iou(mask, expected):.3f}")


if __name__ == "__main__":
    main()
