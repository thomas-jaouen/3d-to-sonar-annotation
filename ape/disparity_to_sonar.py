"""Project above-ground KITTI disparity points into a virtual sonar fan."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ape.sonar_poc import project


def camera_parameters(path):
    matrices = {}
    for line in path.read_text(encoding="ascii").splitlines():
        key, _, values = line.partition(":")
        if key in {"P0", "P1"}:
            matrices[key] = np.array(values.split(), dtype=float).reshape(3, 4)
    left, right = matrices["P0"], matrices["P1"]
    return dict(fx=left[0, 0], fy=left[1, 1], cx=left[0, 2], cy=left[1, 2],
                baseline_m=left[0, 3] / left[0, 0] - right[0, 3] / right[0, 0]), (
                    left[0, 2] - right[0, 2]
                )


def ground_plane(points):
    """Find the dominant near-horizontal plane in candidate road points."""
    if len(points) < 30:
        raise ValueError("Too few valid road points to estimate the ground plane")
    rng = np.random.default_rng(6)
    if len(points) > 5000:
        points = points[rng.choice(len(points), 5000, replace=False)]
    best = np.zeros(len(points), dtype=bool)
    for _ in range(300):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length == 0 or abs(normal[1]) < 0.95 * length:
            continue
        inliers = np.abs((points - a) @ (normal / length)) <= 0.12
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(30, 0.2 * len(points)):
        raise ValueError("No dominant ground plane found in the road region")
    center = points[best].mean(axis=0)
    _, _, vectors = np.linalg.svd(points[best] - center, full_matrices=False)
    normal = vectors[-1]
    if normal[1] > 0:
        normal = -normal
    return normal, -normal @ center


def render_fan(mask, config):
    """Resample the polar occupancy grid into a blue-to-yellow fan with the camera origin marked."""
    rows, cols = mask.shape
    r0, r1 = config["range_m"]
    a0, a1 = config["azimuth_deg"]
    height = 640
    half_width = int(np.ceil(height * np.sin(np.radians(a1))))
    y, x = np.indices((height, 2 * half_width + 1))
    lateral = (x - half_width) * r1 / height
    forward = (height - y - 0.5) * r1 / height
    distance = np.hypot(lateral, forward)
    angle = np.degrees(np.arctan2(lateral, forward))
    row = np.floor((distance - r0) * rows / (r1 - r0)).astype(int)
    col = np.floor((angle - a0) * cols / (a1 - a0)).astype(int)
    visible = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    raster = np.zeros(visible.shape, dtype=np.uint8)
    raster[visible] = 18
    raster[visible] += mask[row[visible], col[visible]].astype(np.uint8) * 220
    intensity = np.asarray(Image.fromarray(raster).filter(ImageFilter.GaussianBlur(0.65)))
    weight = np.clip((intensity.astype(float) - 18) / 220, 0, 1)[..., None]
    blue = np.array([22, 49, 121])
    yellow = np.array([255, 225, 55])
    color = np.zeros((*raster.shape, 3), dtype=np.uint8)
    color[visible] = np.round(blue + weight[visible] * (yellow - blue)).astype(np.uint8)

    # Add bottom padding so the marker is centered on the fan's origin.
    output = Image.new("RGB", (color.shape[1], height + 10))
    output.paste(Image.fromarray(color))
    ImageDraw.Draw(output).ellipse(
        (half_width - 5, height - 5, half_width + 5, height + 5), fill=(255, 40, 40)
    )
    return output


def main():
    root = Path("data/kitti_stereo_2012/training")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disparity", type=Path, default=root / "disp_noc/000006_10.png")
    parser.add_argument("--calibration", type=Path, default=root / "calib/000006.txt")
    parser.add_argument("--out", type=Path, default=Path("data/kitti_sonar"))
    parser.add_argument("--min-height", type=float, default=0.20, help="Height above ground in metres")
    args = parser.parse_args()
    if not np.isfinite(args.min_height) or args.min_height < 0:
        parser.error("--min-height must be finite and nonnegative")
    config, disparity_offset = camera_parameters(args.calibration)
    with Image.open(args.disparity) as image:
        encoded = np.array(image)
    if encoded.ndim != 2 or not np.issubdtype(encoded.dtype, np.integer) or encoded.dtype.itemsize < 2:
        parser.error("Expected a KITTI 16-bit disparity PNG")
    disparity = encoded.astype(np.float64) / 256 - disparity_offset
    y, x = np.nonzero((encoded > 0) & (disparity > 0))
    z = config["fx"] * config["baseline_m"] / disparity[y, x]
    points = np.column_stack(((x - config["cx"]) * z / config["fx"],
                              (y - config["cy"]) * z / config["fy"], z))

    height, width = encoded.shape
    road = ((y > 0.58 * height) & (x > 0.33 * width) & (x < 0.67 * width)
            & (z >= 5) & (z <= 45) & (points[:, 1] > 0.7) & (points[:, 1] < 2.5))
    normal, offset = ground_plane(points[road])
    above = (points @ normal + offset) > args.min_height
    selected = np.zeros(encoded.shape, dtype=bool)
    selected[y[above], x[above]] = True

    config.update(sonar_from_left=np.eye(4), range_m=[1, 50], azimuth_deg=[-40, 40],
                  elevation_deg=[-20, 20], sonar_shape=[400, 512])
    polar = project(disparity, selected, config)
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(selected.astype(np.uint8) * 255).save(args.out / "above_ground.png")
    Image.fromarray(polar.astype(np.uint8) * 255).save(args.out / "sonar_mask_polar.png")
    render_fan(polar, config).save(args.out / "sonar_fan.png")
    print(f"Estimated camera height: {offset:.2f} m")
    print(f"Above-ground pixels: {selected.sum():,}; occupied sonar bins: {polar.sum():,}")


if __name__ == "__main__":
    main()
