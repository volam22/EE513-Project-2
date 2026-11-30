"""EE 513 Project 2: reproduce a compact example from saved RAW files.

Run from the project folder:
    python reproduce.py

To repeat a longer CNN training experiment on the included crop:
    python reproduce.py --train-steps 800

This runs on one example burst and one RAW/HEIC pair. It does not
recreate the 13-scene statistics or all three exposure references.
"""

import argparse
import ast
import io
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rawpy
from PIL import Image, ImageCms, ImageOps
from pillow_heif import register_heif_opener
from scipy.ndimage import convolve

BLACK = 528.0
WHITE = 3582.0
SPAN = WHITE - BLACK
MARGIN_GREEN = 16
MIN_NCC = 0.985

# These kernels match Cell C2.11 in the project notebook.
K_G = np.array([
    [0, 0, -1, 0, 0], [0, 0, 2, 0, 0],
    [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0],
    [0, 0, -1, 0, 0]
], dtype=np.float32) / 8.0
K_H = np.array([
    [0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0],
    [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0],
    [0, 0, 0.5, 0, 0]
], dtype=np.float32) / 8.0
K_V = K_H.T.copy()
K_D = np.array([
    [0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0],
    [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0],
    [0, 0, -1.5, 0, 0]
], dtype=np.float32) / 8.0


def pack_bggr(mosaic):
    assert mosaic.ndim == 2 and all(n % 2 == 0 for n in mosaic.shape)
    return np.stack([
        mosaic[0::2, 0::2], mosaic[0::2, 1::2],
        mosaic[1::2, 0::2], mosaic[1::2, 1::2]
    ], axis=-1)


def unpack_bggr(packed):
    h, w, channels = packed.shape
    assert channels == 4
    mosaic = np.empty((2 * h, 2 * w), dtype=packed.dtype)
    mosaic[0::2, 0::2] = packed[..., 0]
    mosaic[0::2, 1::2] = packed[..., 1]
    mosaic[1::2, 0::2] = packed[..., 2]
    mosaic[1::2, 1::2] = packed[..., 3]
    return mosaic


def normalized_mosaic(raw_dn):
    return np.clip((raw_dn.astype(np.float32) - BLACK) / SPAN, 0.0, 1.0)


def estimate_shift(reference, current):
    # Match the green sensor samples only, keeping Bayer phase intact.
    ref_green = reference[0::2, 1::2].astype(np.float32)
    cur_green = current[0::2, 1::2].astype(np.float32)
    ref_smooth = cv2.GaussianBlur(ref_green, (0, 0), 1.2)
    cur_smooth = cv2.GaussianBlur(cur_green, (0, 0), 1.2)
    m = MARGIN_GREEN
    response = cv2.matchTemplate(
        cur_smooth, ref_smooth[m:-m, m:-m], cv2.TM_CCOEFF_NORMED
    )
    _, peak, _, (x, y) = cv2.minMaxLoc(response)
    dx_green, dy_green = x - m, y - m
    if not np.isfinite(peak) or peak < MIN_NCC or abs(dx_green) == m or abs(dy_green) == m:
        raise RuntimeError(f"Burst alignment failed: NCC={peak:.5f}, shift=({dx_green},{dy_green})")
    return (2 * dx_green, 2 * dy_green, float(peak))


def average_burst(root, out_dir):
    burst = np.load(root / "repro_data" / "capture1_raw_16x512.npy", allow_pickle=False)
    if burst.shape != (16, 512, 512) or burst.dtype != np.uint16:
        raise ValueError("Expected 16 original uint16 BGGR crops of 512 x 512")

    reference = burst[1]  # Original Cell T16 uses Frame 2.
    shifts = [estimate_shift(reference, frame) for frame in burst]

    # The GitHub stack has no extra pixels around each crop. Use a shared
    # interior so every integer shift reads valid Bayer samples, without wrap.
    border = 2 * MARGIN_GREEN
    top, bottom = border, burst.shape[1] - border
    left, right = border, burst.shape[2] - border
    aligned = []
    for frame, (dx, dy, _) in zip(burst, shifts):
        aligned.append(frame[top + dy:bottom + dy, left + dx:right + dx].astype(np.float32))
    aligned = np.stack(aligned)
    assert aligned.shape == (16, 448, 448)
    average_dn = aligned.mean(axis=0, dtype=np.float64).astype(np.float32)
    np.save(out_dir / "capture1_averaged_interior.npy", average_dn)
    Image.fromarray(np.round(normalized_mosaic(average_dn) * 255).astype(np.uint8)).save(
        out_dir / "capture1_averaged_preview.png"
    )
    print("Capture 1: aligned 16 original Bayer crops")
    print(f"  Shared interior: {average_dn.shape}")
    print(f"  Minimum NCC: {min(shift[2] for shift in shifts):.6f}")
    print("  This shared interior is not the original full 512 x 512 reference.")
    return aligned, average_dn, shifts


def run_cnn(root, out_dir, aligned, average_dn):
    session = ort.InferenceSession(
        str(root / "models" / "partC_raw_denoiser.onnx"),
        providers=["CPUExecutionProvider"]
    )
    sample = normalized_mosaic(aligned[0])
    packed = pack_bggr(sample)
    tensor = np.ascontiguousarray(packed.transpose(2, 0, 1)[None], dtype=np.float32)
    output = session.run([session.get_outputs()[0].name], {
        session.get_inputs()[0].name: tensor
    })[0]
    if output.shape != tensor.shape or not np.isfinite(output).all():
        raise RuntimeError("Unexpected CNN inference output")
    result = unpack_bggr(np.clip(output[0].transpose(1, 2, 0), 0.0, 1.0))
    Image.fromarray(np.round(result * 255).astype(np.uint8)).save(
        out_dir / "capture1_cnn_mosaic_preview.png"
    )
    # The test image contributes to the 16-frame average, so this is only
    # a quick demonstration, not the held-out denoising result in the report.
    reference = normalized_mosaic(average_dn)
    def psnr(a, b):
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return float("inf") if mse == 0.0 else float(-10.0 * np.log10(mse))
    scores = {
        "in_sample_noisy_vs_16_frame_mean_psnr_db": psnr(reference, sample),
        "in_sample_cnn_vs_16_frame_mean_psnr_db": psnr(reference, result)
    }
    print("Part B: saved CNN ONNX model ran on the aligned RAW sample")
    print("  Note: these PSNR scores are not held-out evaluation metrics")
    return scores


def demonstrate_training(average_dn, steps):
    if steps <= 0:
        print("Part B: training skipped. Use --train-steps 800 to retrain a demonstration model.")
        return None
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # Same 39,332-parameter six-convolution network as Cell B2.5.
    class RawDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.Conv2d(4, 32, 3, padding=1), nn.ReLU()]
            for _ in range(4):
                layers.extend([nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()])
            layers.append(nn.Conv2d(32, 4, 3, padding=1))
            self.noise_predictor = nn.Sequential(*layers)
            nn.init.zeros_(self.noise_predictor[-1].weight)
            nn.init.zeros_(self.noise_predictor[-1].bias)
        def forward(self, x):
            return x - self.noise_predictor(x)

    torch.manual_seed(51332)
    rng = np.random.default_rng(51332)
    net = RawDenoiser().to("cpu")
    assert sum(p.numel() for p in net.parameters()) == 39332
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    packed = pack_bggr(normalized_mosaic(average_dn))
    train = packed[:, :140, :]
    if train.shape[0] < 64 or train.shape[1] < 64:
        raise RuntimeError("Not enough RAW data for 64 x 64 training patches")
    last_loss = float("nan")
    for step in range(steps):
        patches = np.stack([
            train[
                (y := int(rng.integers(0, train.shape[0] - 63))):y + 64,
                (x := int(rng.integers(0, train.shape[1] - 63))):x + 64
            ] for _ in range(8)
        ]).astype(np.float32)
        clean = torch.from_numpy(patches.transpose(0, 3, 1, 2).copy())
        # Original synthetic noise model from ISO 160 calibration.
        signal_dn = clean * SPAN
        noisy = (0.590189050 * torch.poisson(signal_dn / 0.590189050)
                 + 1.460119917 * torch.randn_like(clean)) / SPAN
        noisy = noisy.clamp(0.0, 1.0)
        optimizer.zero_grad(set_to_none=True)
        predicted = net(noisy * 32.0)
        loss = F.mse_loss(predicted, clean * 32.0)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item() / 32.0 ** 2)
    print(f"Part B: trained a NEW demonstration model on the cropped reference: {steps} steps")
    print("  This is not the saved model and does not reproduce the original train/validation split.")
    return {"training_demo_steps": steps, "last_normalized_mse": last_loss}


def mhc_bggr(mosaic):
    h, w = mosaic.shape
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[1::2, 1::2, 0] = mosaic[1::2, 1::2]
    rgb[0::2, 1::2, 1] = mosaic[0::2, 1::2]
    rgb[1::2, 0::2, 1] = mosaic[1::2, 0::2]
    rgb[0::2, 0::2, 2] = mosaic[0::2, 0::2]
    estimate = convolve(mosaic, K_G, mode="mirror")
    rgb[0::2, 0::2, 1] = estimate[0::2, 0::2]
    rgb[1::2, 1::2, 1] = estimate[1::2, 1::2]
    estimate = convolve(mosaic, K_H, mode="mirror")
    rgb[1::2, 0::2, 0] = estimate[1::2, 0::2]
    rgb[0::2, 1::2, 2] = estimate[0::2, 1::2]
    estimate = convolve(mosaic, K_V, mode="mirror")
    rgb[0::2, 1::2, 0] = estimate[0::2, 1::2]
    rgb[1::2, 0::2, 2] = estimate[1::2, 0::2]
    estimate = convolve(mosaic, K_D, mode="mirror")
    rgb[0::2, 0::2, 0] = estimate[0::2, 0::2]
    rgb[1::2, 1::2, 2] = estimate[1::2, 1::2]
    return rgb


def render_isp(root, out_dir):
    data_dir = root / "repro_data"
    parts = data_dir / "calibration_parts"
    with np.load(parts / "lens_shading_top.npz", allow_pickle=False) as f:
        top = f["gain"].copy()
    with np.load(parts / "lens_shading_bottom.npz", allow_pickle=False) as f:
        bottom = f["gain"].copy()
    gain_map = np.concatenate([top, bottom], axis=0)
    with np.load(parts / "hot_pixel_mask.npz", allow_pickle=False) as f:
        bad_mask = f["mask"].copy()
    ccm = np.load(root / "models" / "isp_A_selected_ccm_matrix.npy", allow_pickle=False).astype(np.float32)
    with np.load(root / "models" / "isp_A_selected_render_parameters.npz", allow_pickle=False) as f:
        exposure = float(f["exposure"])
        sharpening = float(f["sharpening_amount"])
    if sharpening != 0.0 or ccm.shape != (3, 3):
        raise RuntimeError("Unexpected rendering settings")

    with rawpy.imread(str(data_dir / "IMG_5488.DNG")) as raw:
        mosaic = raw.raw_image_visible.copy().astype(np.float32)
        desc = raw.color_desc.decode("ascii", errors="replace").replace("\x00", "")
        pattern = "".join(desc[int(i)] for i in raw.raw_pattern.flat)
        wb_coeff = np.asarray(raw.camera_whitebalance, dtype=np.float64)
    if mosaic.shape != (3024, 4032) or pattern != "BGGR":
        raise RuntimeError(f"Unexpected RAW shape/pattern: {mosaic.shape}, {pattern}")
    if gain_map.shape != mosaic.shape or bad_mask.shape != mosaic.shape:
        raise RuntimeError("Calibration maps must match sensor dimensions")

    gains = {"R": [], "G": [], "B": []}
    for color, value in zip(desc, wb_coeff):
        if color in gains and np.isfinite(value) and value > 0:
            gains[color].append(float(value))
    if not all(gains.values()):
        raise RuntimeError("No valid R/G/B white-balance metadata in RAW")
    green = float(np.mean(gains["G"]))
    red_gain = float(np.mean(gains["R"])) / green
    blue_gain = float(np.mean(gains["B"])) / green

    # Black, lens shading, same-color defect correction, and DNG white balance.
    mosaic -= BLACK
    np.maximum(mosaic, 0.0, out=mosaic)
    mosaic *= gain_map
    h, w = mosaic.shape
    corrected = 0
    for y, x in np.argwhere(bad_mask):
        neighbors = []
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                if not (dy == 0 and dx == 0):
                    yy, xx = int(y + dy), int(x + dx)
                    if 0 <= yy < h and 0 <= xx < w and not bad_mask[yy, xx]:
                        neighbors.append(float(mosaic[yy, xx]))
        if neighbors:
            mosaic[y, x] = np.median(neighbors)
            corrected += 1
    mosaic[0::2, 0::2] *= np.float32(blue_gain)
    mosaic[1::2, 1::2] *= np.float32(red_gain)
    mosaic /= np.float32(SPAN)
    np.clip(mosaic, 0.0, 1.0, out=mosaic)

    rgb = mhc_bggr(mosaic)
    del mosaic
    denoised = cv2.bilateralFilter(
        np.ascontiguousarray(rgb), d=5, sigmaColor=0.020,
        sigmaSpace=2, borderType=cv2.BORDER_DEFAULT
    )
    del rgb
    color_linear = np.matmul(denoised, ccm.T).astype(np.float32)
    del denoised
    np.maximum(color_linear, 0.0, out=color_linear)
    color_linear *= np.float32(exposure)
    luminance = (0.2126 * color_linear[..., 0] + 0.7152 * color_linear[..., 1]
                 + 0.0722 * color_linear[..., 2])
    color_linear /= 1.0 + luminance[..., None]
    np.clip(color_linear, 0.0, 1.0, out=color_linear)
    rgb8 = np.round(color_linear * 255.0).astype(np.uint8)
    oriented = np.ascontiguousarray(np.rot90(rgb8, k=3))
    assert oriented.shape == (4032, 3024, 3)
    Image.fromarray(oriented, mode="RGB").save(out_dir / "capture3_isp.png")
    print(f"Part A: saved the full-resolution ISP image; corrected {corrected} known defect pixels")
    return Image.fromarray(oriented, mode="RGB")


def load_phone_image(path):
    register_heif_opener()
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        icc = image.info.get("icc_profile")
        image = image.convert("RGB")
        if icc:
            try:
                image = ImageCms.profileToProfile(
                    image, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                    ImageCms.createProfile("sRGB"), outputMode="RGB"
                )
            except Exception as exc:
                print(f"  NOTE: iPhone ICC conversion was skipped: {exc}")
        return image.copy()


def prepare_yolo_input(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    ratio = min(640 / h, 640 / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = 640 - new_w, 640 - new_h
    left, top = int(round(pad_w / 2 - 0.1)), int(round(pad_h / 2 - 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= np.float32(255.0)
    return tensor, {"w": w, "h": h, "sx": new_w / w, "sy": new_h / h, "left": left, "top": top}


def class_aware_nms(boxes, scores, classes):
    kept = []
    for class_id in np.unique(classes):
        order = np.where(classes == class_id)[0]
        order = order[np.argsort(scores[order])[::-1]]
        while len(order):
            best = int(order[0])
            kept.append(best)
            remaining = order[1:]
            if not len(remaining):
                break
            current = boxes[best]
            others = boxes[remaining]
            x1 = np.maximum(current[0], others[:, 0])
            y1 = np.maximum(current[1], others[:, 1])
            x2 = np.minimum(current[2], others[:, 2])
            y2 = np.minimum(current[3], others[:, 3])
            intersection = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
            area1 = (current[2] - current[0]) * (current[3] - current[1])
            area2 = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
            iou = intersection / np.maximum(area1 + area2 - intersection, 1e-12)
            order = remaining[iou <= 0.50]
    return sorted(kept, key=lambda i: scores[i], reverse=True)[:300]


def detector_detections(session, class_names, image):
    inp, geo = prepare_yolo_input(image)
    output = session.run([session.get_outputs()[0].name], {
        session.get_inputs()[0].name: inp
    })[0]
    if output.shape != (1, 84, 8400) or not np.isfinite(output).all():
        raise RuntimeError(f"Unexpected YOLO output: {output.shape}")
    predictions = output[0].T
    xywh, probabilities = predictions[:, :4], predictions[:, 4:]
    classes = np.argmax(probabilities, axis=1)
    scores = np.max(probabilities, axis=1)
    selected = scores >= 0.25
    xywh, scores, classes = xywh[selected], scores[selected], classes[selected]
    if not len(scores):
        return []
    cx, cy, bw, bh = xywh.T
    boxes = np.stack([
        (cx - bw / 2 - geo["left"]) / geo["sx"],
        (cy - bh / 2 - geo["top"]) / geo["sy"],
        (cx + bw / 2 - geo["left"]) / geo["sx"],
        (cy + bh / 2 - geo["top"]) / geo["sy"]
    ], axis=1)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, geo["w"])
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, geo["h"])
    valid = (np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
             & ((boxes[:, 2] - boxes[:, 0]) > 1) & ((boxes[:, 3] - boxes[:, 1]) > 1))
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    if not len(scores):
        return []
    kept = class_aware_nms(boxes, scores, classes)
    return [{"class": class_names[int(classes[i])],
             "class_id": int(classes[i]), "confidence": float(scores[i]),
             "xyxy": boxes[i].astype(float).tolist()} for i in kept]


def run_detection(root, isp_image, out_dir):
    phone_image = load_phone_image(root / "repro_data" / "IMG_5489.HEIC")
    session = ort.InferenceSession(
        str(root / "models" / "yolo11n_pretrained.onnx"),
        providers=["CPUExecutionProvider"]
    )
    metadata = session.get_modelmeta().custom_metadata_map
    names = ast.literal_eval(metadata["names"])
    if isinstance(names, dict):
        names = {int(k): str(v) for k, v in names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(names)}
    detections = {
        "classical_isp": detector_detections(session, names, isp_image),
        "iphone_camera": detector_detections(session, names, phone_image)
    }
    print("Part C: YOLO11n detections for one separately captured image pair")
    for key, values in detections.items():
        print(f"  {key}: {len(values)} objects")
    # Counts are not detection accuracy because there are no ground-truth labels.
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-steps", type=int, default=20,
                        help="Train a demonstration CNN on this crop; use 0 to skip or 800 for the full step count")
    args = parser.parse_args()
    root = args.project_root.resolve()
    out_dir = root / "reproduction_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned, avg, shifts = average_burst(root, out_dir)
    metrics = run_cnn(root, out_dir, aligned, avg)
    training = demonstrate_training(avg, args.train_steps)
    isp_image = render_isp(root, out_dir)
    detections = run_detection(root, isp_image, out_dir)

    summary = {
        "scope": "One Capture 1 burst crop and one Capture 3 RAW/HEIC scene pair",
        "limitations": [
            "Only the shared 448 x 448 interior can be aligned using the included 512 x 512 crops.",
            "CNN comparison against the 16-frame mean is not a held-out evaluation.",
            "The training demonstration has a different crop split from the original 800-step experiment.",
            "One scene does not reproduce the 13-scene detection statistics in results2.json.",
            "iPhone HEIC and RawCam DNG were taken in separate exposures."
        ],
        "min_burst_ncc": min(s[2] for s in shifts),
        "raw_sensor_shifts_xy_pixels": [[int(dx), int(dy)] for dx, dy, _ in shifts],
        "denoiser_demo": metrics,
        "training_demo": training,
        "detections": detections
    }
    with open(out_dir / "reproduction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(f"PASS: Wrote reproduction files to {out_dir}")
    print("This is a compact reproduction example, not a regeneration of every reported statistic.")


if __name__ == "__main__":
    main()
