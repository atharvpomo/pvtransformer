"""
PVTransformer Training Script for nuScenes Dataset
===================================================
Based on: "PVTransformer: Point-to-Voxel Transformer for Scalable 3D Object Detection"

TensorRT compatibility changes (training behaviour is identical):
  1. BEVScatter uses scatter_() instead of index assignment → exports as
     ScatterElements in ONNX, replaced by PillarScatterPlugin at TRT build time.
  2. GELU uses approximate='tanh' → decomposes to supported ONNX ops on any TRT version.
  3. num_pts stays as a tensor throughout → ONNX tracer handles it correctly.

Requirements:
    pip install torch torchvision nuscenes-devkit numpy pyquaternion

Dataset:
    Download nuScenes from https://www.nuscenes.org/download
    Set NUSCENES_ROOT below to your dataset path.
"""

import os
import math
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from pyquaternion import Quaternion


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

class Config:
    # ── Dataset ──────────────────────────────
    NUSCENES_ROOT = "/home/atharvsh/Downloads/v1.0-mini"  # local nuScenes mini path
    NUSCENES_VER  = "v1.0-mini"                           # use mini split
    NUM_FRAMES    = 1

    # ── Voxelization ─────────────────────────
    POINT_CLOUD_RANGE = [-51.2, -51.2, -5.0,
                          51.2,  51.2,  3.0]
    VOXEL_SIZE        = [0.4, 0.4, 8.0]   # coarser BEV grid for lower GPU memory
    MAX_POINTS_PER_VOXEL = 32
    MAX_NUM_VOXELS       = 20000

    # ── Model ────────────────────────────────
    IN_CHANNELS  = 5       # x, y, z, intensity, time-offset
    HIDDEN_DIM   = 128
    NUM_HEADS    = 4
    FF_DIM       = 256
    DROPOUT      = 0.1

    # ── BEV grid (derived) ───────────────────
    BEV_H = int((POINT_CLOUD_RANGE[3] - POINT_CLOUD_RANGE[0]) / VOXEL_SIZE[0])  # 512
    BEV_W = int((POINT_CLOUD_RANGE[4] - POINT_CLOUD_RANGE[1]) / VOXEL_SIZE[1])  # 512

    # ── Backbone ─────────────────────────────
    BACKBONE_CHANNELS = [128, 128, 256]
    BACKBONE_STRIDES  = [1,   2,   2  ]

    # ── Detection ────────────────────────────
    # Collapsed classes:
    #   vehicle     : car, truck, bus, trailer, construction_vehicle
    #   two_wheeler : motorcycle, bicycle
    #   pedestrian  : human.pedestrian.*
    #   traffic_cone: movable_object.trafficcone
    #   barrier     : movable_object.barrier
    CLASSES = [
        "vehicle",
        "two_wheeler",
        "pedestrian",
        "traffic_cone",
        "barrier",
    ]
    NUM_CLASSES = len(CLASSES)

    # ── Training ─────────────────────────────
    BATCH_SIZE    = 1
    NUM_WORKERS   = 0
    EPOCHS        = 20
    WARMUP_EPOCHS = 1
    LR_PEAK       = 1e-3
    LR_WARMUP     = 3e-4
    WEIGHT_DECAY  = 0.01
    GRAD_CLIP     = 35.0
    POINT_DEPTH   = "FC-PV"   # lighter than FC-PP-PV (removes point self-attention)

    # ── Misc ─────────────────────────────────
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
    SAVE_DIR  = "./checkpoints"
    LOG_EVERY = 50


cfg = Config()


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class NuScenesDataset(Dataset):
    CLASS_MAP = {c: i for i, c in enumerate(cfg.CLASSES)}

    @staticmethod
    def _map_nuscenes_category(category_name: str) -> Optional[str]:
        """Map nuScenes category string to collapsed class name."""
        if category_name.startswith((
            "vehicle.car",
            "vehicle.truck",
            "vehicle.bus",
            "vehicle.trailer",
            "vehicle.construction",
        )):
            return "vehicle"
        if category_name.startswith(("vehicle.motorcycle", "vehicle.bicycle")):
            return "two_wheeler"
        if category_name.startswith("human.pedestrian"):
            return "pedestrian"
        if category_name == "movable_object.trafficcone":
            return "traffic_cone"
        if category_name == "movable_object.barrier":
            return "barrier"
        return None

    def __init__(self, nusc: NuScenes, split: str = "train"):
        self.nusc    = nusc
        self.split   = split
        self.samples = self._load_split(split)

    def _load_split(self, split: str) -> List[dict]:
        from nuscenes.utils.splits import create_splits_scenes
        splits      = create_splits_scenes()
        scene_names = set(splits["train"] if split == "train" else splits["val"])
        return [
            s for s in self.nusc.sample
            if self.nusc.get("scene", s["scene_token"])["name"] in scene_names
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample               = self.samples[idx]
        points               = self._load_points(sample)
        boxes, labels        = self._load_annotations(sample)
        voxels, coords, npts = voxelize(points)
        return {
            "voxels":  torch.from_numpy(voxels).float(),
            "coords":  torch.from_numpy(coords).long(),
            "num_pts": torch.from_numpy(npts).long(),
            "boxes":   torch.from_numpy(boxes).float(),
            "labels":  torch.from_numpy(labels).long(),
        }

    def _load_points(self, sample: dict) -> np.ndarray:
        sd      = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        pc      = LidarPointCloud.from_file(
                      os.path.join(self.nusc.dataroot, sd["filename"]))
        pts     = pc.points.T                                    # (N, 4)
        pts     = np.concatenate([pts, np.zeros((len(pts), 1))], axis=1)  # +time
        return pts.astype(np.float32)

    def _load_annotations(self, sample: dict) -> Tuple[np.ndarray, np.ndarray]:
        boxes, labels = [], []
        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)
            cls_name = self._map_nuscenes_category(ann["category_name"])
            if cls_name is None:
                continue
            cx, cy, cz = ann["translation"]
            w,  l,  h  = ann["size"]
            yaw         = Quaternion(ann["rotation"]).yaw_pitch_roll[0]
            boxes.append([cx, cy, cz, l, w, h, yaw])
            labels.append(self.CLASS_MAP[cls_name])
        if not boxes:
            return np.zeros((0, 7), np.float32), np.zeros((0,), np.int64)
        return np.array(boxes, np.float32), np.array(labels, np.int64)


def voxelize(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixed voxelization — static output shapes, compatible with VoxelGeneratorPlugin.
    Returns:
        voxels  : (V, MAX_PTS, C)
        coords  : (V, 3)  [z, y, x]
        num_pts : (V,)
    """
    pc_range = np.array(cfg.POINT_CLOUD_RANGE)
    vsize    = np.array(cfg.VOXEL_SIZE)
    max_pts  = cfg.MAX_POINTS_PER_VOXEL
    max_vox  = cfg.MAX_NUM_VOXELS

    mask = (
        (points[:, 0] >= pc_range[0]) & (points[:, 0] < pc_range[3]) &
        (points[:, 1] >= pc_range[1]) & (points[:, 1] < pc_range[4]) &
        (points[:, 2] >= pc_range[2]) & (points[:, 2] < pc_range[5])
    )
    points = points[mask]

    shifted    = points[:, :3] - pc_range[:3]
    coords_xyz = (shifted / vsize).astype(np.int32)
    grid_size  = np.ceil((pc_range[3:] - pc_range[:3]) / vsize).astype(np.int32)

    keys = (coords_xyz[:, 2] * grid_size[1] * grid_size[0]
            + coords_xyz[:, 1] * grid_size[0]
            + coords_xyz[:, 0])

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    if len(unique_keys) > max_vox:
        unique_keys = unique_keys[:max_vox]
        valid_mask  = inverse < max_vox
        points      = points[valid_mask]
        inverse     = inverse[valid_mask]

    V       = len(unique_keys)
    C       = points.shape[1]
    voxels  = np.zeros((V, max_pts, C), dtype=np.float32)
    num_pts = np.zeros(V, dtype=np.int32)

    for pt_idx in range(len(points)):
        v = inverse[pt_idx]
        if v >= V:
            continue
        n = num_pts[v]
        if n < max_pts:
            voxels[v, n] = points[pt_idx]
            num_pts[v]  += 1

    # first-occurrence coords per voxel
    coords_full = np.stack(
        [coords_xyz[:, 2], coords_xyz[:, 1], coords_xyz[:, 0]], axis=1)
    vox_coords = np.zeros((V, 3), dtype=np.int32)
    seen = {}
    for i in range(len(points)):
        v = inverse[i]
        if v < V and v not in seen:
            vox_coords[v] = coords_full[i]
            seen[v] = True

    return voxels, vox_coords, num_pts


def collate_fn(batch: List[Dict]) -> Dict:
    out = {k: [] for k in batch[0]}
    for i, sample in enumerate(batch):
        for k, v in sample.items():
            if k == "coords":
                bidx = torch.full((len(v), 1), i, dtype=torch.long)
                v    = torch.cat([bidx, v], dim=1)   # (V, 4) b,z,y,x
            out[k].append(v)
    out["voxels"]  = torch.cat(out["voxels"],  dim=0)
    out["coords"]  = torch.cat(out["coords"],  dim=0)
    out["num_pts"] = torch.cat(out["num_pts"], dim=0)
    return out


# ─────────────────────────────────────────────
# POINT ARCHITECTURE
# ─────────────────────────────────────────────

class PointTransformerLayer(nn.Module):
    """
    Multi-head self-attention over points within a pillar (PP layer).
    TRT note: GELU(approximate='tanh') decomposes to Mul/Tanh/Add which
    are native TRT ops, avoiding the need for TRT >= 8.2 native GELU support.
    """
    def __init__(self, dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                            batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(approximate='tanh'),   # TRT-safe: tanh approx ✓
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x2, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x  = self.norm1(x + x2)
        x  = self.norm2(x + self.ff(x))
        return x


class PointToVoxelCrossAttention(nn.Module):
    """
    Residual cross-attention: RQ = maxpool(pts) + Q_learnable → voxel vec (PV layer).
    TRT note: torch.arange + comparison ops export cleanly to ONNX opset 17.
    num_pts stays as a tensor — never converted to Python scalar.
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.query_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.query_embed, std=0.02)
        self.cross_attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                                  batch_first=True)
        self.norm        = nn.LayerNorm(dim)

    def forward(self, points: torch.Tensor, num_pts: torch.Tensor) -> torch.Tensor:
        V, P, d = points.shape

        # build padding mask — stays as tensor ops throughout (ONNX-safe)
        mask        = (torch.arange(P, device=points.device).unsqueeze(0)
                       >= num_pts.unsqueeze(1))          # (V, P) bool
        pts_masked  = points.clone()
        pts_masked[mask] = -1e4
        max_feat    = pts_masked.max(dim=1, keepdim=True).values  # (V,1,d)
        query       = max_feat + self.query_embed.expand(V, -1, -1)

        voxel, _    = self.cross_attn(query, points, points,
                                      key_padding_mask=mask)
        return self.norm(voxel.squeeze(1))               # (V, d)


class PointArchitecture(nn.Module):
    """
    FC → PP self-attn → PV cross-attn
    Depth: 'FC' | 'FC-PV' | 'FC-PP-PV'
    """
    def __init__(self, in_channels: int, hidden_dim: int, num_heads: int,
                 ff_dim: int, depth: str = "FC-PP-PV", dropout: float = 0.1):
        super().__init__()
        self.depth = depth
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.pp = (PointTransformerLayer(hidden_dim, num_heads, ff_dim, dropout)
                   if "PP" in depth else None)
        self.pv = (PointToVoxelCrossAttention(hidden_dim, num_heads, dropout)
                   if "PV" in depth else None)
        if self.pv is None:
            self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, voxels: torch.Tensor, num_pts: torch.Tensor) -> torch.Tensor:
        V, P, _ = voxels.shape
        x = self.fc(voxels.view(V * P, -1)).view(V, P, -1)

        mask = (torch.arange(P, device=x.device).unsqueeze(0)
                >= num_pts.unsqueeze(1))

        if self.pp is not None:
            x = self.pp(x, key_padding_mask=mask)

        if self.pv is not None:
            return self.pv(x, num_pts)

        x[mask] = -1e4
        return self.out_norm(x.max(dim=1).values)


# ─────────────────────────────────────────────
# BEV SCATTER
# ─────────────────────────────────────────────

class BEVScatter(nn.Module):
    """
    Scatters per-voxel features onto a dense BEV grid.

    TRT compatibility:
        Uses scatter_() instead of direct index assignment so that torch.onnx
        exports this as a ScatterElements ONNX node.  When building the TRT
        engine the export script replaces it with PillarScatterPlugin
        (libnvinfer_plugin, available since TRT 8.2).

    Training behaviour is numerically identical to the original implementation.
    """
    def __init__(self, bev_h: int, bev_w: int, dim: int):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.dim   = dim

    def forward(self,
                voxel_feats: torch.Tensor,   # (V, d)
                coords:      torch.Tensor,   # (V, 4)  [b, z, y, x]
                batch_size:  int) -> torch.Tensor:
        H, W, d = self.bev_h, self.bev_w, self.dim
        B       = batch_size

        b = coords[:, 0]
        y = coords[:, 2].clamp(0, H - 1)
        x = coords[:, 3].clamp(0, W - 1)

        # flat index in (B*H*W,) space
        flat_idx = b * H * W + y * W + x                   # (V,)

        # scatter into flat buffer then reshape
        # scatter_() exports as ScatterElements in ONNX (axis=0)
        bev_flat = torch.zeros(B * H * W, d,
                               device=voxel_feats.device,
                               dtype=voxel_feats.dtype)
        idx      = flat_idx.unsqueeze(1).expand(-1, d)     # (V, d)
        bev_flat.scatter_(0, idx, voxel_feats)

        # (B*H*W, d) → (B, H, W, d) → (B, d, H, W)
        return (bev_flat.view(B, H, W, d)
                        .permute(0, 3, 1, 2)
                        .contiguous())


# ─────────────────────────────────────────────
# BEV BACKBONE
# ─────────────────────────────────────────────

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class BEVBackbone(nn.Module):
    """Multi-scale 2D CNN.  All ops are native TRT — no changes needed."""
    def __init__(self, in_channels: int, channels: List[int], strides: List[int]):
        super().__init__()
        self.stages = nn.ModuleList()
        c = in_channels
        for out_c, s in zip(channels, strides):
            self.stages.append(nn.Sequential(
                ConvBNReLU(c, out_c, s=s, p=s // 2 if s > 1 else 1),
                ConvBNReLU(out_c, out_c),
                ConvBNReLU(out_c, out_c),
            ))
            c = out_c
        self.out_channels = sum(channels)

        self.ups  = nn.ModuleList()
        scale = 1
        for out_c, s in zip(channels, strides):
            scale *= s
            self.ups.append(
                nn.ConvTranspose2d(out_c, out_c, scale, scale)
                if scale > 1 else nn.Identity()
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for stage, up in zip(self.stages, self.ups):
            x = stage(x)
            feats.append(up(x))
        return torch.cat(feats, dim=1)


# ─────────────────────────────────────────────
# DETECTION HEAD
# ─────────────────────────────────────────────

class CenterHead(nn.Module):
    """Simplified CenterPoint head.  All ops are native TRT."""
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        mid = 64
        self.heatmap = nn.Sequential(
            ConvBNReLU(in_channels, mid), nn.Conv2d(mid, num_classes, 1))
        self.reg = nn.Sequential(
            ConvBNReLU(in_channels, mid), nn.Conv2d(mid, 8, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"heatmap": self.heatmap(x), "reg": self.reg(x)}


# ─────────────────────────────────────────────
# FULL MODEL
# ─────────────────────────────────────────────

class PVTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.HIDDEN_DIM
        self.point_arch = PointArchitecture(
            in_channels=cfg.IN_CHANNELS, hidden_dim=d,
            num_heads=cfg.NUM_HEADS, ff_dim=cfg.FF_DIM,
            depth=cfg.POINT_DEPTH, dropout=cfg.DROPOUT)
        self.scatter  = BEVScatter(cfg.BEV_H, cfg.BEV_W, d)
        self.backbone = BEVBackbone(d, cfg.BACKBONE_CHANNELS, cfg.BACKBONE_STRIDES)
        self.head     = CenterHead(self.backbone.out_channels, cfg.NUM_CLASSES)

    def forward(self,
                voxels:     torch.Tensor,
                coords:     torch.Tensor,
                num_pts:    torch.Tensor,
                batch_size: int) -> Dict[str, torch.Tensor]:
        vox_feats = self.point_arch(voxels, num_pts)
        bev       = self.scatter(vox_feats, coords, batch_size)
        feats     = self.backbone(bev)
        return self.head(feats)


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────

def focal_loss(pred: torch.Tensor, target: torch.Tensor,
               alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    pred  = pred.sigmoid().clamp(1e-6, 1 - 1e-6)
    pos   = target.eq(1).float()
    neg   = target.lt(1).float()
    nw    = (1 - target).pow(beta)
    loss  = -pos * (1 - pred).pow(alpha) * pred.log()
    loss -= neg * nw * pred.pow(alpha) * (1 - pred).log()
    return loss.sum() / pos.sum().clamp(min=1)


class PVTLoss(nn.Module):
    def __init__(self, bev_h: int, bev_w: int,
                 pc_range: List[float], voxel_size: List[float]):
        super().__init__()
        self.bev_h      = bev_h
        self.bev_w      = bev_w
        self.pc_range   = pc_range
        self.voxel_size = voxel_size

    def _encode_targets(self, boxes, labels, num_classes, device):
        B, H, W = len(boxes), self.bev_h, self.bev_w
        heatmap = torch.zeros(B, num_classes, H, W, device=device)
        reg_map = torch.zeros(B, 8, H, W, device=device)
        pr, vs  = self.pc_range, self.voxel_size

        for b, (bxs, lbs) in enumerate(zip(boxes, labels)):
            for box, cls in zip(bxs, lbs):
                cx, cy = box[0].item(), box[1].item()
                gx = int((cx - pr[0]) / vs[0])
                gy = int((cy - pr[1]) / vs[1])
                if not (0 <= gx < W and 0 <= gy < H):
                    continue
                sigma = 2
                for dy in range(-sigma * 3, sigma * 3 + 1):
                    for dx in range(-sigma * 3, sigma * 3 + 1):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < W and 0 <= ny < H:
                            g = math.exp(-(dx**2 + dy**2) / (2 * sigma**2))
                            heatmap[b, cls, ny, nx] = max(
                                heatmap[b, cls, ny, nx].item(), g)
                l, w, h, yaw = box[3], box[4], box[5], box[6]
                reg_map[b, 0, gy, gx] = cx - (pr[0] + gx * vs[0])
                reg_map[b, 1, gy, gx] = cy - (pr[1] + gy * vs[1])
                reg_map[b, 2, gy, gx] = box[2]
                reg_map[b, 3, gy, gx] = l.log().clamp(-5, 5) if l > 0 else 0
                reg_map[b, 4, gy, gx] = w.log().clamp(-5, 5) if w > 0 else 0
                reg_map[b, 5, gy, gx] = h.log().clamp(-5, 5) if h > 0 else 0
                reg_map[b, 6, gy, gx] = math.sin(yaw.item())
                reg_map[b, 7, gy, gx] = math.cos(yaw.item())
        return heatmap, reg_map

    def forward(self, preds, boxes_list, labels_list):
        device      = preds["heatmap"].device
        num_classes = preds["heatmap"].shape[1]
        hm_tgt, reg_tgt = self._encode_targets(
            boxes_list, labels_list, num_classes, device)

        hm_loss  = focal_loss(preds["heatmap"], hm_tgt)
        pos_mask = hm_tgt.max(dim=1, keepdim=True).values.eq(1).float()
        reg_loss = (F.l1_loss(preds["reg"] * pos_mask, reg_tgt * pos_mask,
                              reduction="sum")
                    / pos_mask.sum().clamp(min=1))
        total = hm_loss + reg_loss
        return {"total": total, "heatmap": hm_loss, "reg": reg_loss}


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def build_lr_schedule(optimizer, cfg: Config, steps_per_epoch: int):
    warmup_steps = cfg.WARMUP_EPOCHS * steps_per_epoch
    total_steps  = cfg.EPOCHS        * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (cfg.LR_WARMUP / cfg.LR_PEAK
                    + (1 - cfg.LR_WARMUP / cfg.LR_PEAK)
                    * step / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, optimizer, scheduler, criterion, epoch, cfg):
    model.train()
    device     = cfg.DEVICE
    total_loss = 0.0
    t0         = time.time()

    for step, batch in enumerate(loader):
        voxels  = batch["voxels"].to(device)
        coords  = batch["coords"].to(device)
        num_pts = batch["num_pts"].to(device)
        boxes   = [b.to(device) for b in batch["boxes"]]
        labels  = [l.to(device) for l in batch["labels"]]
        B       = int(coords[:, 0].max().item()) + 1

        preds  = model(voxels, coords, num_pts, B)
        losses = criterion(preds, boxes, labels)
        loss   = losses["total"]

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

        if (step + 1) % cfg.LOG_EVERY == 0:
            lr      = optimizer.param_groups[0]["lr"]
            avg     = total_loss / (step + 1)
            elapsed = time.time() - t0
            print(f"Epoch [{epoch+1}/{cfg.EPOCHS}] "
                  f"Step [{step+1}/{len(loader)}] "
                  f"Loss: {avg:.4f} "
                  f"(hm={losses['heatmap']:.4f}, reg={losses['reg']:.4f}) "
                  f"LR: {lr:.6f}  {elapsed:.1f}s")

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, cfg):
    model.eval()
    total_loss = 0.0
    device     = cfg.DEVICE

    for batch in loader:
        voxels  = batch["voxels"].to(device)
        coords  = batch["coords"].to(device)
        num_pts = batch["num_pts"].to(device)
        boxes   = [b.to(device) for b in batch["boxes"]]
        labels  = [l.to(device) for l in batch["labels"]]
        B       = int(coords[:, 0].max().item()) + 1

        preds       = model(voxels, coords, num_pts, B)
        losses      = criterion(preds, boxes, labels)
        total_loss += losses["total"].item()

    return total_loss / len(loader)


def main():
    print(f"Device : {cfg.DEVICE}")
    print(f"Classes: {cfg.CLASSES}")

    nusc      = NuScenes(version=cfg.NUSCENES_VER, dataroot=cfg.NUSCENES_ROOT,
                         verbose=False)
    train_ds  = NuScenesDataset(nusc, "train")
    val_ds    = NuScenesDataset(nusc, "val")

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
                              num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False,
                              num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
                              pin_memory=True)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    model     = PVTransformer(cfg).to(cfg.DEVICE)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params/1e6:.1f}M")

    optimizer = AdamW(model.parameters(), lr=cfg.LR_PEAK,
                      weight_decay=cfg.WEIGHT_DECAY)
    scheduler = build_lr_schedule(optimizer, cfg, len(train_loader))
    criterion = PVTLoss(cfg.BEV_H, cfg.BEV_W,
                        cfg.POINT_CLOUD_RANGE, cfg.VOXEL_SIZE)

    Path(cfg.SAVE_DIR).mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(cfg.EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                     criterion, epoch, cfg)
        val_loss   = validate(model, val_loader, criterion, cfg)

        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{cfg.EPOCHS} | "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f}")
        print(f"{'='*60}\n")

        ckpt = {
            "epoch":      epoch + 1,
            "state_dict": model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "val_loss":   val_loss,
            "cfg":        cfg.__dict__,
        }
        torch.save(ckpt, os.path.join(cfg.SAVE_DIR, "last.pth"))

        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(cfg.SAVE_DIR, "best.pth"))
            print(f"  New best val loss: {best_val:.4f}")

    print("Training complete.")


if __name__ == "__main__":
    main()