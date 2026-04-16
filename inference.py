import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from nuscenes.nuscenes import NuScenes

from pv_transformer import (
    Config,
    PVTransformer,
    NuScenesDataset,
    collate_fn,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference with trained PVTransformer checkpoint.")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pth", help="Path to checkpoint file.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="Dataset split.")
    parser.add_argument("--sample-idx", type=int, default=0, help="Index of sample in selected split.")
    parser.add_argument("--topk", type=int, default=20, help="Number of top heatmap detections to print.")
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.2,
        help="Minimum confidence to keep a decoded detection.",
    )
    return parser


@torch.no_grad()
def decode_topk(preds: dict, cfg: Config, topk: int, score_thresh: float):
    heatmap = preds["heatmap"].sigmoid()[0]  # (C,H,W), single sample
    reg = preds["reg"][0]  # (8,H,W)
    _, h, w = heatmap.shape

    # Local-max suppression on heatmap to reduce duplicated neighboring detections.
    pooled = F.max_pool2d(heatmap.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    peak_mask = (heatmap == pooled).float()
    peak_scores = heatmap * peak_mask

    flat_scores = peak_scores.view(-1)
    k = min(topk, flat_scores.numel())
    scores, inds = torch.topk(flat_scores, k=k)

    dets = []
    for score, ind in zip(scores, inds):
        if score.item() < score_thresh:
            continue
        cls_id = int(ind.item() // (h * w))
        rem = int(ind.item() % (h * w))
        gy = rem // w
        gx = rem % w

        off_x = float(reg[0, gy, gx].item())
        off_y = float(reg[1, gy, gx].item())
        cz = float(reg[2, gy, gx].item())
        log_l = float(reg[3, gy, gx].item())
        log_w = float(reg[4, gy, gx].item())
        log_h = float(reg[5, gy, gx].item())
        sin_yaw = float(reg[6, gy, gx].item())
        cos_yaw = float(reg[7, gy, gx].item())

        x = cfg.POINT_CLOUD_RANGE[0] + gx * cfg.VOXEL_SIZE[0] + off_x
        y = cfg.POINT_CLOUD_RANGE[1] + gy * cfg.VOXEL_SIZE[1] + off_y
        l = float(torch.exp(torch.tensor(log_l)).item())
        bw = float(torch.exp(torch.tensor(log_w)).item())
        bh = float(torch.exp(torch.tensor(log_h)).item())
        yaw = float(torch.atan2(torch.tensor(sin_yaw), torch.tensor(cos_yaw)).item())

        dets.append(
            {
                "score": float(score.item()),
                "class": cfg.CLASSES[cls_id],
                "x": x,
                "y": y,
                "z": cz,
                "l": l,
                "w": bw,
                "h": bh,
                "yaw": yaw,
            }
        )

    return dets


def main():
    args = build_argparser().parse_args()

    cfg = Config()
    device = torch.device(cfg.DEVICE)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Using device: {device}")
    print(f"Loading checkpoint: {ckpt_path}")

    nusc = NuScenes(version=cfg.NUSCENES_VER, dataroot=cfg.NUSCENES_ROOT, verbose=False)
    ds = NuScenesDataset(nusc, split=args.split)

    if args.sample_idx < 0 or args.sample_idx >= len(ds):
        raise IndexError(f"sample-idx {args.sample_idx} out of range [0, {len(ds)-1}]")

    sample = ds[args.sample_idx]
    batch = collate_fn([sample])

    model = PVTransformer(cfg).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    voxels = batch["voxels"].to(device)
    coords = batch["coords"].to(device)
    num_pts = batch["num_pts"].to(device)

    preds = model(voxels, coords, num_pts, batch_size=1)
    max_score = float(preds["heatmap"].sigmoid().max().item())
    detections = decode_topk(preds, cfg, topk=args.topk, score_thresh=args.score_thresh)

    print(f"\nSplit: {args.split} | Sample index: {args.sample_idx}")
    print(f"Max heatmap score in sample: {max_score:.6f}")
    print(f"Detections kept (score >= {args.score_thresh}): {len(detections)}\n")
    if len(detections) == 0:
        print("No detections passed threshold. Try a lower threshold like 0.01 or 0.001.")
        print("Tip: run with --score-thresh 0.0 to inspect raw top-k outputs.\n")

    for i, det in enumerate(detections, start=1):
        print(
            f"{i:02d}. cls={det['class']:12s} score={det['score']:.3f} "
            f"xyz=({det['x']:.2f}, {det['y']:.2f}, {det['z']:.2f}) "
            f"lwh=({det['l']:.2f}, {det['w']:.2f}, {det['h']:.2f}) "
            f"yaw={det['yaw']:.2f}"
        )


if __name__ == "__main__":
    main()
