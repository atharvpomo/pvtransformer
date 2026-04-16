"""
PVTransformer Training Script for nuScenes Dataset
===================================================
Based on: "PVTransformer: Point-to-Voxel Transformer for Scalable 3D Object Detection"

Requirements:
    pip install torch torchvision nuscenes-devkit numpy scipy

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

# nuScenes devkit
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

class Config:
    # ── Dataset ──────────────────────────────
    NUSCENES_ROOT   = "/home/atharvsh/Downloads/v1.0-mini"  # <-- nuScenes mini path
    NUSCENES_VER    = "v1.0-mini"                           # mini version for quick experiments
    NUM_FRAMES      = 1                         # sweep aggregation (1 = single frame)

    # ── Voxelization ─────────────────────────
    POINT_CLOUD_RANGE = [-51.2, -51.2, -5.0,
                          51.2,  51.2,  3.0]   # [x_min,y_min,z_min, x_max,y_max,z_max]
    VOXEL_SIZE        = [0.4, 0.4, 8.0]        # pillar: large z covers full height
    MAX_POINTS_PER_VOXEL = 32
    MAX_NUM_VOXELS       = 20000

    # ── Point / Model ────────────────────────
    IN_CHANNELS     = 5      # x, y, z, intensity, time-offset
    HIDDEN_DIM      = 128
    NUM_HEADS       = 4
    FF_DIM          = 256    # feedforward dim in transformer
    DROPOUT         = 0.1

    # ── Voxel backbone ───────────────────────
    BEV_H = int((POINT_CLOUD_RANGE[3] - POINT_CLOUD_RANGE[0]) / VOXEL_SIZE[0])  # 512
    BEV_W = int((POINT_CLOUD_RANGE[4] - POINT_CLOUD_RANGE[1]) / VOXEL_SIZE[1])  # 512
    BACKBONE_CHANNELS = [128, 128, 256]
    BACKBONE_STRIDES  = [1,   2,   2  ]

    # ── Detection ────────────────────────────
    # Collapsed classes:
    #   - vehicle      : car, truck, bus, trailer, construction_vehicle
    #   - two_wheeler  : motorcycle, bicycle
    #   - pedestrian   : pedestrian
    #   - traffic_cone : traffic_cone
    #   - barrier      : barrier
    CLASSES = [
        "vehicle",
        "two_wheeler",
        "pedestrian",
        "traffic_cone",
        "barrier",
    ]
    NUM_CLASSES = len(CLASSES)

    # ── Training ─────────────────────────────
    BATCH_SIZE      = 1   # lighter on memory
    NUM_WORKERS     = 0   # avoid multiprocessing issues
    EPOCHS          = 20   # shorter run to start
    WARMUP_EPOCHS   = 1
    LR_PEAK         = 1e-3
    LR_WARMUP       = 3e-4
    WEIGHT_DECAY    = 0.01
    GRAD_CLIP       = 35.0

    # ── Misc ─────────────────────────────────
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
    SAVE_DIR  = "./checkpoints"
    LOG_EVERY = 50   # steps


cfg = Config()


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class NuScenesDataset(Dataset):
    """
    Loads nuScenes LiDAR point clouds and ground-truth boxes.
    Applies simple point-cloud-range filtering and voxelization.
    """

    CLASS_MAP = {c: i for i, c in enumerate(cfg.CLASSES)}

    @staticmethod
    def _map_nuscenes_category(category_name: str) -> Optional[str]:
        """Map nuScenes fine-grained category string to collapsed detection class."""
        # vehicle.* classes we keep
        if category_name.startswith(
            (
                "vehicle.car",
                "vehicle.truck",
                "vehicle.bus",
                "vehicle.trailer",
                "vehicle.construction",
            )
        ):
            return "vehicle"

        # two-wheelers
        if category_name.startswith(("vehicle.motorcycle", "vehicle.bicycle")):
            return "two_wheeler"

        # nuScenes uses pedestrian.* sub-classes (adult, child, police_officer, ...)
        if category_name.startswith("human.pedestrian"):
            return "pedestrian"

        # nuScenes names traffic cone as movable_object.trafficcone
        if category_name == "movable_object.trafficcone":
            return "traffic_cone"

        if category_name == "movable_object.barrier":
            return "barrier"

        return None

    def __init__(self, nusc: NuScenes, split: str = "train"):
        self.nusc  = nusc
        self.split = split
        self.samples = self._load_split(split)

    def _load_split(self, split: str) -> List[dict]:
        train_scenes = self._get_split_scenes(split)
        samples = []
        for sample in self.nusc.sample:
            scene = self.nusc.get("scene", sample["scene_token"])
            if scene["name"] in train_scenes:
                samples.append(sample)
        return samples

    def _get_split_scenes(self, split: str) -> set:
        """Return scene names for the requested split."""
        # nuScenes official split (mini has 8 train scenes)
        from nuscenes.utils.splits import create_splits_scenes
        splits = create_splits_scenes()
        return set(splits["train"] if split == "train" else splits["val"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        points = self._load_points(sample)
        boxes, labels = self._load_annotations(sample)
        voxels, coords, num_pts = voxelize(points)
        return {
            "voxels":    torch.from_numpy(voxels).float(),   # (V, P, C)
            "coords":    torch.from_numpy(coords).long(),    # (V, 3) [z,y,x]
            "num_pts":   torch.from_numpy(num_pts).long(),   # (V,)
            "boxes":     torch.from_numpy(boxes).float(),    # (N, 7) cx,cy,cz,l,w,h,yaw
            "labels":    torch.from_numpy(labels).long(),    # (N,)
        }

    def _load_points(self, sample: dict) -> np.ndarray:
        lidar_token = sample["data"]["LIDAR_TOP"]
        sd = self.nusc.get("sample_data", lidar_token)
        pc_path = os.path.join(self.nusc.dataroot, sd["filename"])
        pc = LidarPointCloud.from_file(pc_path)
        # pc.points shape: (4, N) → x,y,z,intensity
        pts = pc.points.T  # (N, 4)
        # Add time offset channel (0 for single frame)
        pts = np.concatenate([pts, np.zeros((len(pts), 1))], axis=1)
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
            q = Quaternion(ann["rotation"])
            yaw = q.yaw_pitch_roll[0]
            boxes.append([cx, cy, cz, l, w, h, yaw])
            labels.append(self.CLASS_MAP[cls_name])
        if len(boxes) == 0:
            return np.zeros((0, 7), np.float32), np.zeros((0,), np.int64)
        return np.array(boxes, np.float32), np.array(labels, np.int64)


def voxelize(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixed voxelization: buckets points into pillars with a static tensor shape.
    Returns:
        voxels  : (V, MAX_PTS, C)
        coords  : (V, 3) in [z, y, x] order
        num_pts : (V,)
    """
    pc_range  = np.array(cfg.POINT_CLOUD_RANGE)
    vsize     = np.array(cfg.VOXEL_SIZE)
    max_pts   = cfg.MAX_POINTS_PER_VOXEL
    max_vox   = cfg.MAX_NUM_VOXELS

    # filter by range
    mask = (
        (points[:, 0] >= pc_range[0]) & (points[:, 0] < pc_range[3]) &
        (points[:, 1] >= pc_range[1]) & (points[:, 1] < pc_range[4]) &
        (points[:, 2] >= pc_range[2]) & (points[:, 2] < pc_range[5])
    )
    points = points[mask]

    # compute voxel indices
    shifted = points[:, :3] - pc_range[:3]
    coords_xyz = (shifted / vsize).astype(np.int32)  # (N, 3) x,y,z indices

    # convert to hash key
    grid_size = np.ceil((pc_range[3:] - pc_range[:3]) / vsize).astype(np.int32)
    keys = (coords_xyz[:, 2] * grid_size[1] * grid_size[0] +
            coords_xyz[:, 1] * grid_size[0] +
            coords_xyz[:, 0])

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    if len(unique_keys) > max_vox:
        # keep first max_vox voxels
        unique_keys = unique_keys[:max_vox]
        valid_mask  = inverse < max_vox
        points      = points[valid_mask]
        inverse     = inverse[valid_mask]

    V = len(unique_keys)
    C = points.shape[1]

    voxels  = np.zeros((V, max_pts, C), dtype=np.float32)
    num_pts = np.zeros(V, dtype=np.int32)

    for i, pt_idx in enumerate(range(len(points))):
        v = inverse[pt_idx]
        if v >= V:
            continue
        n = num_pts[v]
        if n < max_pts:
            voxels[v, n] = points[pt_idx]
            num_pts[v]  += 1

    # build coords [z, y, x] for sparse indexing
    coords_full = np.stack([
        coords_xyz[:, 2], coords_xyz[:, 1], coords_xyz[:, 0]
    ], axis=1)
    # take first occurrence per unique key
    vox_coords = np.zeros((V, 3), dtype=np.int32)
    seen = {}
    for i in range(len(points)):
        v = inverse[i]
        if v < V and v not in seen:
            vox_coords[v] = coords_full[i]
            seen[v] = True

    return voxels, vox_coords, num_pts


def collate_fn(batch: List[Dict]) -> Dict:
    """Collate variable-size voxel batches by stacking with batch index."""
    out = {k: [] for k in batch[0]}
    for i, sample in enumerate(batch):
        for k, v in sample.items():
            if k in ("voxels", "coords", "num_pts"):
                if k == "coords":
                    # prepend batch index
                    bidx = torch.full((len(v), 1), i, dtype=torch.long)
                    v    = torch.cat([bidx, v], dim=1)  # (V, 4) b,z,y,x
                out[k].append(v)
            else:
                out[k].append(v)
    out["voxels"]  = torch.cat(out["voxels"],  dim=0)
    out["coords"]  = torch.cat(out["coords"],  dim=0)
    out["num_pts"] = torch.cat(out["num_pts"], dim=0)
    return out


# ─────────────────────────────────────────────
# POINT ARCHITECTURE — PVTransformer
# ─────────────────────────────────────────────

class PointTransformerLayer(nn.Module):
    """
    Standard multi-head self-attention over points within a voxel (PP layer).
    Input/output shape: (N*V, P, d)  where P = max points per voxel.
    """
    def __init__(self, dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ff   = nn.Sequential(
            nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, dim), nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        # x: (V, P, d)
        x2, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + x2)
        x = self.norm2(x + self.ff(x))
        return x


class PointToVoxelCrossAttention(nn.Module):
    """
    Cross-attention aggregation: single residual-query → voxel feature vector (PV layer).
    Implements: RQ = maxpool(points) + Q_learnable
                V  = CrossAttn(q=RQ, k=points, v=points)
    Input:
        points : (V, P, d)
        num_pts: (V,)   — used to build key padding mask
    Output:
        voxel  : (V, d)
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.query_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.query_embed, std=0.02)
        self.cross_attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm        = nn.LayerNorm(dim)

    def forward(self, points: torch.Tensor, num_pts: torch.Tensor) -> torch.Tensor:
        V, P, d = points.shape

        # residual query: max pool + learnable offset
        # mask padding positions before max pool
        mask = torch.arange(P, device=points.device).unsqueeze(0) >= num_pts.unsqueeze(1)
        pts_masked = points.clone()
        pts_masked[mask] = -1e4
        max_feat = pts_masked.max(dim=1, keepdim=True).values       # (V, 1, d)
        query    = max_feat + self.query_embed.expand(V, -1, -1)    # (V, 1, d)

        # key padding mask for cross-attn (True = ignore)
        kp_mask = mask  # (V, P)

        voxel, _ = self.cross_attn(query, points, points, key_padding_mask=kp_mask)
        voxel    = self.norm(voxel.squeeze(1))  # (V, d)
        return voxel


class PointArchitecture(nn.Module):
    """
    Full point encoding pipeline:
      raw points → FC → PP self-attn → PV cross-attn → voxel features
    Depth options match Table IV in the paper:
      'FC'        : single FC only
      'FC-PV'     : FC + cross-attention  (PVTransformer 3f baseline)
      'FC-PP-PV'  : FC + self-attn + cross-attention  (PVTransformer 3f L)
    """
    def __init__(
        self,
        in_channels: int,
        hidden_dim:  int,
        num_heads:   int,
        ff_dim:      int,
        depth:       str = "FC-PP-PV",
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.depth = depth
        self.fc    = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.pp = PointTransformerLayer(hidden_dim, num_heads, ff_dim, dropout) \
                    if "PP" in depth else None
        self.pv = PointToVoxelCrossAttention(hidden_dim, num_heads, dropout) \
                    if "PV" in depth else None

        if self.pv is None:
            # fallback: plain max pool
            self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, voxels: torch.Tensor, num_pts: torch.Tensor) -> torch.Tensor:
        """
        voxels  : (V, P, C_in)
        num_pts : (V,)
        returns : (V, hidden_dim)
        """
        V, P, _ = voxels.shape

        # FC applied pointwise → reshape for BN
        x = voxels.view(V * P, -1)
        x = self.fc(x)
        x = x.view(V, P, -1)

        # build padding mask: True = padded position
        mask = torch.arange(P, device=x.device).unsqueeze(0) >= num_pts.unsqueeze(1)

        if self.pp is not None:
            x = self.pp(x, key_padding_mask=mask)

        if self.pv is not None:
            return self.pv(x, num_pts)
        else:
            # plain max pool fallback
            x[mask] = -1e4
            feat = x.max(dim=1).values
            return self.out_norm(feat)


# ─────────────────────────────────────────────
# VOXEL ARCHITECTURE — BEV Backbone
# ─────────────────────────────────────────────

class BEVScatter(nn.Module):
    """Scatter voxel features to a dense BEV pseudo-image."""
    def __init__(self, bev_h: int, bev_w: int, dim: int):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.dim   = dim

    def forward(
        self,
        voxel_feats: torch.Tensor,   # (V_total, d)
        coords:      torch.Tensor,   # (V_total, 4) [batch, z, y, x]
        batch_size:  int,
    ) -> torch.Tensor:
        B  = batch_size
        H  = self.bev_h
        W  = self.bev_w
        bev = torch.zeros(B, self.dim, H, W, device=voxel_feats.device)
        b   = coords[:, 0]
        y   = coords[:, 2].clamp(0, H - 1)
        x   = coords[:, 3].clamp(0, W - 1)
        bev[b, :, y, x] = voxel_feats
        return bev  # (B, d, H, W)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class BEVBackbone(nn.Module):
    """
    Simplified 2D CNN backbone over BEV feature map.
    Multi-scale: outputs feature maps at each stride for FPN-style fusion.
    """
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

        # upsample each stage back to stride-1 resolution for concat
        self.ups = nn.ModuleList()
        scale = 1
        for out_c, s in zip(channels, strides):
            scale *= s
            self.ups.append(
                nn.ConvTranspose2d(out_c, out_c, scale, scale) if scale > 1
                else nn.Identity()
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for stage, up in zip(self.stages, self.ups):
            x = stage(x)
            feats.append(up(x))
        return torch.cat(feats, dim=1)   # (B, sum_channels, H, W)


# ─────────────────────────────────────────────
# DETECTION HEAD — CenterPoint style
# ─────────────────────────────────────────────

class CenterHead(nn.Module):
    """
    Simplified CenterPoint detection head.
    Predicts per-class heatmap + shared offset/size/yaw regression.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        mid = 64
        # heatmap (one per class)
        self.heatmap = nn.Sequential(
            ConvBNReLU(in_channels, mid, k=3, p=1),
            nn.Conv2d(mid, num_classes, 1),
        )
        # regression: cx_offset, cy_offset, cz, log_l, log_w, log_h, sin(yaw), cos(yaw)
        self.reg = nn.Sequential(
            ConvBNReLU(in_channels, mid, k=3, p=1),
            nn.Conv2d(mid, 8, 1),
        )

        # Start with low heatmap prior probability to stabilize focal training.
        # This mirrors CenterNet/CenterPoint-style initialization.
        heatmap_logits = self.heatmap[-1]
        if isinstance(heatmap_logits, nn.Conv2d) and heatmap_logits.bias is not None:
            nn.init.constant_(heatmap_logits.bias, -2.19)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "heatmap": self.heatmap(x),   # (B, num_classes, H, W)
            "reg":     self.reg(x),        # (B, 8, H, W)
        }


# ─────────────────────────────────────────────
# FULL MODEL
# ─────────────────────────────────────────────

class PVTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.HIDDEN_DIM

        # 1. Point architecture
        self.point_arch = PointArchitecture(
            in_channels = cfg.IN_CHANNELS,
            hidden_dim  = d,
            num_heads   = cfg.NUM_HEADS,
            ff_dim      = cfg.FF_DIM,
            depth       = "FC-PP-PV",
            dropout     = cfg.DROPOUT,
        )

        # 2. Scatter to BEV
        self.scatter = BEVScatter(cfg.BEV_H, cfg.BEV_W, d)

        # 3. BEV backbone
        self.backbone = BEVBackbone(
            in_channels = d,
            channels    = cfg.BACKBONE_CHANNELS,
            strides     = cfg.BACKBONE_STRIDES,
        )

        # 4. Detection head
        self.head = CenterHead(self.backbone.out_channels, cfg.NUM_CLASSES)

    def forward(
        self,
        voxels:  torch.Tensor,   # (V, P, C)
        coords:  torch.Tensor,   # (V, 4) [b, z, y, x]
        num_pts: torch.Tensor,   # (V,)
        batch_size: int,
    ) -> Dict[str, torch.Tensor]:
        # Point encoding → voxel features
        vox_feats = self.point_arch(voxels, num_pts)      # (V, d)

        # Scatter to BEV image
        bev = self.scatter(vox_feats, coords, batch_size) # (B, d, H, W)

        # Backbone
        feats = self.backbone(bev)                         # (B, C_out, H, W)

        # Detection head
        preds = self.head(feats)
        return preds


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────

def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0):
    """
    CenterPoint heatmap focal loss (CornerNet variant).
    pred, target: (B, C, H, W), target in [0, 1]
    """
    pred    = pred.sigmoid().clamp(1e-6, 1 - 1e-6)
    pos     = target.eq(1).float()
    neg     = target.lt(1).float()
    neg_w   = (1 - target).pow(beta)

    loss  = -pos * (1 - pred).pow(alpha) * pred.log()
    loss -= neg * neg_w * pred.pow(alpha) * (1 - pred).log()
    return loss.sum() / pos.sum().clamp(min=1)


class PVTLoss(nn.Module):
    def __init__(self, bev_h: int, bev_w: int, pc_range: List[float], voxel_size: List[float]):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.pc_range   = pc_range
        self.voxel_size = voxel_size

    def _encode_targets(
        self,
        boxes:      List[torch.Tensor],   # list of (N_i, 7)
        labels:     List[torch.Tensor],   # list of (N_i,)
        num_classes: int,
        device:     torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build Gaussian heatmap and regression targets on BEV grid."""
        B  = len(boxes)
        H  = self.bev_h
        W  = self.bev_w
        heatmap = torch.zeros(B, num_classes, H, W, device=device)
        reg_map = torch.zeros(B, 8, H, W, device=device)

        for b, (bxs, lbs) in enumerate(zip(boxes, labels)):
            for box, cls in zip(bxs, lbs):
                cx, cy = box[0].item(), box[1].item()
                px_range = self.pc_range
                # map to grid
                gx = int((cx - px_range[0]) / self.voxel_size[0])
                gy = int((cy - px_range[1]) / self.voxel_size[1])
                if not (0 <= gx < W and 0 <= gy < H):
                    continue
                # Gaussian splash (sigma=2)
                sigma = 2
                for dy in range(-sigma * 3, sigma * 3 + 1):
                    for dx in range(-sigma * 3, sigma * 3 + 1):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < W and 0 <= ny < H:
                            g = math.exp(-(dx**2 + dy**2) / (2 * sigma**2))
                            heatmap[b, cls, ny, nx] = max(heatmap[b, cls, ny, nx].item(), g)
                # regression at center
                l, w, h, yaw = box[3], box[4], box[5], box[6]
                reg_map[b, 0, gy, gx] = cx - (px_range[0] + gx * self.voxel_size[0])
                reg_map[b, 1, gy, gx] = cy - (px_range[1] + gy * self.voxel_size[1])
                reg_map[b, 2, gy, gx] = box[2]
                reg_map[b, 3, gy, gx] = l.log().clamp(-5, 5) if l > 0 else 0
                reg_map[b, 4, gy, gx] = w.log().clamp(-5, 5) if w > 0 else 0
                reg_map[b, 5, gy, gx] = h.log().clamp(-5, 5) if h > 0 else 0
                reg_map[b, 6, gy, gx] = math.sin(yaw.item())
                reg_map[b, 7, gy, gx] = math.cos(yaw.item())

        return heatmap, reg_map

    def forward(
        self,
        preds:      Dict[str, torch.Tensor],
        boxes_list: List[torch.Tensor],
        labels_list: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        device      = preds["heatmap"].device
        num_classes = preds["heatmap"].shape[1]

        heatmap_tgt, reg_tgt = self._encode_targets(
            boxes_list, labels_list, num_classes, device
        )

        hm_loss  = focal_loss(preds["heatmap"], heatmap_tgt)

        # regression loss only at positive positions
        pos_mask = heatmap_tgt.max(dim=1, keepdim=True).values.eq(1).float()
        reg_loss = F.l1_loss(
            preds["reg"] * pos_mask,
            reg_tgt     * pos_mask,
            reduction="sum"
        ) / pos_mask.sum().clamp(min=1)

        total = hm_loss + reg_loss
        return {"total": total, "heatmap": hm_loss, "reg": reg_loss}


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def build_lr_schedule(optimizer, cfg: Config, steps_per_epoch: int):
    """Linear warmup + cosine decay."""
    warmup_steps = cfg.WARMUP_EPOCHS * steps_per_epoch
    total_steps  = cfg.EPOCHS * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return cfg.LR_WARMUP / cfg.LR_PEAK + (1 - cfg.LR_WARMUP / cfg.LR_PEAK) * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model:     PVTransformer,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: PVTLoss,
    epoch:     int,
    cfg:       Config,
):
    model.train()
    device     = cfg.DEVICE
    total_loss = 0.0
    t0         = time.time()

    for step, batch in enumerate(loader):
        voxels  = batch["voxels"].to(device)    # (V_total, P, C)
        coords  = batch["coords"].to(device)    # (V_total, 4)
        num_pts = batch["num_pts"].to(device)   # (V_total,)
        boxes   = [b.to(device) for b in batch["boxes"]]
        labels  = [l.to(device) for l in batch["labels"]]

        batch_size = coords[:, 0].max().item() + 1

        preds  = model(voxels, coords, num_pts, int(batch_size))
        losses = criterion(preds, boxes, labels)
        loss   = losses["total"]

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (step + 1) % cfg.LOG_EVERY == 0:
            lr  = optimizer.param_groups[0]["lr"]
            avg = total_loss / (step + 1)
            elapsed = time.time() - t0
            print(
                f"Epoch [{epoch+1}/{cfg.EPOCHS}] "
                f"Step [{step+1}/{len(loader)}] "
                f"Loss: {avg:.4f} "
                f"(hm={losses['heatmap']:.4f}, reg={losses['reg']:.4f}) "
                f"LR: {lr:.6f} "
                f"Time: {elapsed:.1f}s"
            )

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model:     PVTransformer,
    loader:    DataLoader,
    criterion: PVTLoss,
    cfg:       Config,
) -> float:
    model.eval()
    device     = cfg.DEVICE
    total_loss = 0.0

    for batch in loader:
        voxels  = batch["voxels"].to(device)
        coords  = batch["coords"].to(device)
        num_pts = batch["num_pts"].to(device)
        boxes   = [b.to(device) for b in batch["boxes"]]
        labels  = [l.to(device) for l in batch["labels"]]
        batch_size = coords[:, 0].max().item() + 1

        preds  = model(voxels, coords, num_pts, int(batch_size))
        losses = criterion(preds, boxes, labels)
        total_loss += losses["total"].item()

    return total_loss / len(loader)


def main():
    print(f"Device : {cfg.DEVICE}")
    print(f"Classes: {cfg.CLASSES}")

    # ── Dataset ──────────────────────────────────────────
    nusc       = NuScenes(version=cfg.NUSCENES_VER, dataroot=cfg.NUSCENES_ROOT, verbose=False)
    train_ds   = NuScenesDataset(nusc, split="train")
    val_ds     = NuScenesDataset(nusc, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, pin_memory=True,
    )
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # ── Model ────────────────────────────────────────────
    model = PVTransformer(cfg).to(cfg.DEVICE)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {num_params/1e6:.1f}M")

    # ── Optimizer & Scheduler ────────────────────────────
    optimizer = AdamW(model.parameters(), lr=cfg.LR_PEAK, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = build_lr_schedule(optimizer, cfg, steps_per_epoch=len(train_loader))

    # ── Loss ─────────────────────────────────────────────
    criterion = PVTLoss(
        bev_h      = cfg.BEV_H,
        bev_w      = cfg.BEV_W,
        pc_range   = cfg.POINT_CLOUD_RANGE,
        voxel_size = cfg.VOXEL_SIZE,
    )

    # ── Save dir ─────────────────────────────────────────
    Path(cfg.SAVE_DIR).mkdir(parents=True, exist_ok=True)

    # ── Training loop ────────────────────────────────────
    best_val = float("inf")
    for epoch in range(cfg.EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, epoch, cfg)
        val_loss   = validate(model, val_loader, criterion, cfg)

        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{cfg.EPOCHS} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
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
            print(f"  ✓ New best val loss: {best_val:.4f}")

    print("Training complete.")


if __name__ == "__main__":
    main()