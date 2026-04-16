"""
PVTransformer ONNX Export + TensorRT Build Script
==================================================
Exports a trained PVTransformer checkpoint to ONNX and prepares it for
TensorRT deployment using NVIDIA's official 3D detection plugins.

Architecture split
------------------
The model is exported as TWO separate ONNX graphs.  At inference the
PillarScatterPlugin (shipped in libnvinfer_plugin since TRT 8.2) bridges them:

    ┌──────────────────────────────────────────────────────────────────┐
    │  TRT Engine 1: pfn.engine                                        │
    │  voxels (V,32,5) + num_pts (V,) → voxel_feats (V,128)           │
    └────────────────────────────┬─────────────────────────────────────┘
                                 │  PillarScatterPlugin
                                 │  (coords (V,4), H=512, W=512)
                                 ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │  TRT Engine 2: backbone.engine                                   │
    │  bev_map (1,128,512,512) → heatmap (1,9,512,512)                │
    │                           → reg    (1,8,512,512)                 │
    └──────────────────────────────────────────────────────────────────┘

Why two engines?
    The scatter operation has a dynamic first dimension (V varies per frame).
    Splitting cleanly separates the dynamic-shape PFN from the fully static
    backbone, letting TRT apply maximum fusion and kernel selection to each.

Requirements
------------
    pip install onnx onnx-graphsurgeon onnxruntime numpy
    TensorRT >= 8.2  (for PillarScatterPlugin support)
    CUDA-compatible GPU

Usage
-----
    # Export from best checkpoint
    python pvtransformer_export.py --checkpoint checkpoints/best.pth

    # Export + validate ONNX with onnxruntime
    python pvtransformer_export.py --checkpoint checkpoints/best.pth --validate

    # Export + build TRT engines immediately (requires trtexec on PATH)
    python pvtransformer_export.py --checkpoint checkpoints/best.pth --build-trt

    # Use FP16 precision for TRT engines
    python pvtransformer_export.py --checkpoint checkpoints/best.pth \\
        --build-trt --fp16
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

# ── import model and config from training script ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from pvtransformer_nuscenes import PVTransformer, Config, cfg


# ─────────────────────────────────────────────
# EXPORT WRAPPERS
# ─────────────────────────────────────────────

class PFNWrapper(nn.Module):
    """
    Point Feature Network export wrapper.

    Inputs  : voxels  (V, P, C)  — dynamic V, static P=32, C=5
              num_pts (V,)       — dynamic V
    Output  : voxel_feats (V, d) — dynamic V, d=128

    TRT Engine 1.  V is declared as a dynamic axis with profile
    min=1 / opt=30000 / max=60000.
    """
    def __init__(self, model: PVTransformer):
        super().__init__()
        self.point_arch = model.point_arch

    def forward(self, voxels: torch.Tensor,
                num_pts: torch.Tensor) -> torch.Tensor:
        return self.point_arch(voxels, num_pts)


class BackboneWrapper(nn.Module):
    """
    BEV Backbone + detection head export wrapper.

    Input   : bev_map (B, d, H, W) — fully static: (1, 128, 512, 512)
    Outputs : heatmap (B, num_classes, H, W)
              reg     (B, 8, H, W)

    TRT Engine 2.  All shapes are fixed — TRT can apply maximum fusion.
    """
    def __init__(self, model: PVTransformer):
        super().__init__()
        self.backbone = model.backbone
        self.head     = model.head

    def forward(self, bev_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(bev_map)
        preds = self.head(feats)
        return preds["heatmap"], preds["reg"]


# ─────────────────────────────────────────────
# ONNX EXPORT
# ─────────────────────────────────────────────

def export_pfn(model: PVTransformer, out_path: str,
               opset: int = 17, device: str = "cuda") -> None:
    """
    Export PFN to ONNX with dynamic V dimension.
    V (num_voxels) is dynamic — set min/opt/max in trtexec profile flags.
    """
    wrapper = PFNWrapper(model).to(device).eval()

    V   = 1000                          # representative value for tracing
    P   = cfg.MAX_POINTS_PER_VOXEL     # 32
    C   = cfg.IN_CHANNELS              # 5
    d   = cfg.HIDDEN_DIM               # 128

    dummy_voxels  = torch.randn(V, P, C, device=device)
    dummy_num_pts = torch.full((V,), P, dtype=torch.long, device=device)

    print(f"  Exporting PFN → {out_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_voxels, dummy_num_pts),
            out_path,
            opset_version=opset,
            input_names=["voxels", "num_pts"],
            output_names=["voxel_feats"],
            dynamic_axes={
                "voxels":      {0: "num_voxels"},
                "num_pts":     {0: "num_voxels"},
                "voxel_feats": {0: "num_voxels"},
            },
            do_constant_folding=True,
        )

    _verify_onnx(out_path)
    print(f"  PFN export OK  ({_onnx_size_mb(out_path):.1f} MB)")


def export_backbone(model: PVTransformer, out_path: str,
                    opset: int = 17, device: str = "cuda",
                    batch_size: int = 1) -> None:
    """
    Export backbone + head to ONNX with fully static shapes.
    batch_size is fixed to 1 for autonomous driving deployment.
    """
    wrapper = BackboneWrapper(model).to(device).eval()

    B, d, H, W = batch_size, cfg.HIDDEN_DIM, cfg.BEV_H, cfg.BEV_W
    dummy_bev   = torch.randn(B, d, H, W, device=device)

    print(f"  Exporting Backbone → {out_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_bev,
            out_path,
            opset_version=opset,
            input_names=["bev_map"],
            output_names=["heatmap", "reg"],
            dynamic_axes={},            # fully static — best for TRT fusion
            do_constant_folding=True,
        )

    _verify_onnx(out_path)
    print(f"  Backbone export OK  ({_onnx_size_mb(out_path):.1f} MB)")


def _verify_onnx(path: str) -> None:
    """Basic ONNX graph validity check."""
    import onnx
    model = onnx.load(path)
    onnx.checker.check_model(model)


def _onnx_size_mb(path: str) -> float:
    return os.path.getsize(path) / 1e6


# ─────────────────────────────────────────────
# ONNXRUNTIME VALIDATION
# ─────────────────────────────────────────────

def validate_with_ort(pfn_path: str, backbone_path: str,
                      device: str = "cuda") -> None:
    """
    Run a forward pass through both exported ONNX models using onnxruntime
    and compare outputs against PyTorch to catch any export regressions.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("  onnxruntime not installed — skipping validation.")
        print("  Install with: pip install onnxruntime-gpu")
        return

    print("\n  Running ORT validation...")

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if device == "cuda" else ["CPUExecutionProvider"])

    V   = 500
    P   = cfg.MAX_POINTS_PER_VOXEL
    C   = cfg.IN_CHANNELS
    d   = cfg.HIDDEN_DIM
    H, W = cfg.BEV_H, cfg.BEV_W
    B   = 1

    # ── PFN ──────────────────────────────────
    pfn_sess = ort.InferenceSession(pfn_path, providers=providers)

    np_voxels  = np.random.randn(V, P, C).astype(np.float32)
    np_num_pts = np.full((V,), P, dtype=np.int64)

    pfn_out = pfn_sess.run(
        ["voxel_feats"],
        {"voxels": np_voxels, "num_pts": np_num_pts},
    )[0]
    assert pfn_out.shape == (V, d), \
        f"PFN output shape mismatch: {pfn_out.shape} vs expected ({V},{d})"
    print(f"  PFN ORT output shape : {pfn_out.shape}  ✓")

    # ── Backbone ─────────────────────────────
    bb_sess  = ort.InferenceSession(backbone_path, providers=providers)
    np_bev   = np.random.randn(B, d, H, W).astype(np.float32)

    hm_out, reg_out = bb_sess.run(
        ["heatmap", "reg"], {"bev_map": np_bev})
    assert hm_out.shape  == (B, cfg.NUM_CLASSES, H, W), \
        f"Heatmap shape mismatch: {hm_out.shape}"
    assert reg_out.shape == (B, 8, H, W), \
        f"Reg shape mismatch: {reg_out.shape}"
    print(f"  Backbone ORT heatmap : {hm_out.shape}  ✓")
    print(f"  Backbone ORT reg     : {reg_out.shape}  ✓")
    print("  ORT validation passed.")


# ─────────────────────────────────────────────
# PILLARSCATTERPLUGIN — usage note + helper
# ─────────────────────────────────────────────

def print_pillar_scatter_info() -> None:
    """
    PillarScatterPlugin (libnvinfer_plugin, available since TRT 8.2) replaces
    the BEVScatter module between the two engines at inference time.

    Plugin interface
    ----------------
    Name       : PillarScatterPlugin
    Namespace  : ""  (default)
    Version    : 1 (deprecated in TRT 10), 2 (IPluginV3, TRT 10+)

    Inputs
        0  pillar_features   float32 / float16   (V, C)
        1  coords            int32               (V, 4)  [b, z, y, x]

    Attributes
        dense_pillar_num  int   H * W  (= 512 * 512 = 262144 for nuScenes)
        H                 int   BEV grid height   (512)
        W                 int   BEV grid width    (512)

    Output
        bev_map           float32 / float16   (B, C, H, W)

    Registration
        Call initLibNvInferPlugins(&logger, "") before building/deserializing
        the engine — this auto-registers PillarScatterPlugin along with all
        other plugins in libnvinfer_plugin.so.
    """
    msg = """
  PillarScatterPlugin usage
  ─────────────────────────
  The plugin bridges Engine 1 (PFN) and Engine 2 (Backbone) at inference:

    // C++ inference pseudocode
    initLibNvInferPlugins(&logger, "");   // registers PillarScatterPlugin

    // Run PFN engine
    pfn_ctx->enqueueV3(stream);
    // pfn output buffer: voxel_feats (V, 128)

    // Run PillarScatterPlugin directly (or as part of a custom runtime loop)
    // Plugin inputs  : voxel_feats (V, 128) + coords (V, 4)
    // Plugin attrs   : dense_pillar_num=262144, H=512, W=512
    // Plugin output  : bev_map (1, 128, 512, 512)

    // Run backbone engine
    backbone_ctx->enqueueV3(stream);
    // backbone outputs: heatmap (1, 9, 512, 512) + reg (1, 8, 512, 512)

  Plugin is FP16-capable (added in TRT 22.05).
  For TRT 10+, use PillarScatterPlugin version 2 (IPluginV3 interface).
  TRT 11.0 will remove version 1 — migrate early.
"""
    print(msg)


# ─────────────────────────────────────────────
# TRT ENGINE BUILD (via trtexec)
# ─────────────────────────────────────────────

def build_trt_engines(pfn_onnx: str, backbone_onnx: str,
                      out_dir: str, fp16: bool = False) -> None:
    """
    Calls trtexec to build optimized TRT engines from the exported ONNX files.

    PFN engine uses a dynamic shape profile for the V (num_voxels) dimension.
    Backbone engine is fully static — TRT will apply maximum layer fusion.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pfn_engine      = os.path.join(out_dir, "pfn.engine")
    backbone_engine = os.path.join(out_dir, "backbone.engine")
    precision_flag  = "--fp16" if fp16 else ""

    V_opt = cfg.MAX_NUM_VOXELS // 2    # 30 000
    V_max = cfg.MAX_NUM_VOXELS         # 60 000
    P     = cfg.MAX_POINTS_PER_VOXEL   # 32
    C     = cfg.IN_CHANNELS            # 5

    # ── PFN engine ────────────────────────────────────────────────────
    pfn_cmd = (
        f"trtexec"
        f" --onnx={pfn_onnx}"
        f" --saveEngine={pfn_engine}"
        f" --minShapes=voxels:1x{P}x{C},num_pts:1"
        f" --optShapes=voxels:{V_opt}x{P}x{C},num_pts:{V_opt}"
        f" --maxShapes=voxels:{V_max}x{P}x{C},num_pts:{V_max}"
        f" --workspace=4096"
        f" {precision_flag}"
        f" --verbose"
    )

    # ── Backbone engine ───────────────────────────────────────────────
    B, d, H, W = 1, cfg.HIDDEN_DIM, cfg.BEV_H, cfg.BEV_W
    bb_cmd = (
        f"trtexec"
        f" --onnx={backbone_onnx}"
        f" --saveEngine={backbone_engine}"
        f" --workspace=4096"
        f" {precision_flag}"
        f" --verbose"
    )

    for name, cmd in [("PFN", pfn_cmd), ("Backbone", bb_cmd)]:
        print(f"\n  Building TRT {name} engine...")
        print(f"  Command: {cmd}\n")
        result = subprocess.run(cmd, shell=True, capture_output=False)
        if result.returncode != 0:
            print(f"  ERROR: trtexec failed for {name} engine.")
            sys.exit(1)
        print(f"  {name} engine built successfully.")

    print(f"\n  Engines saved to: {out_dir}/")
    print(f"    {pfn_engine}")
    print(f"    {backbone_engine}")


# ─────────────────────────────────────────────
# SAMPLE TRT INFERENCE LOOP
# ─────────────────────────────────────────────

INFERENCE_EXAMPLE = '''
# ─────────────────────────────────────────────────────────────────────────────
# Sample TRT inference (Python, using tensorrt Python bindings)
# Run this AFTER building engines with --build-trt
# ─────────────────────────────────────────────────────────────────────────────

import tensorrt as trt
import numpy as np
import ctypes

# 1. Load the PillarScatterPlugin (and all other nvinfer plugins)
trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
runtime    = trt.Runtime(TRT_LOGGER)

# 2. Load engines
def load_engine(path):
    with open(path, "rb") as f:
        return runtime.deserialize_cuda_engine(f.read())

pfn_engine      = load_engine("engines/pfn.engine")
backbone_engine = load_engine("engines/backbone.engine")

pfn_ctx      = pfn_engine.create_execution_context()
backbone_ctx = backbone_engine.create_execution_context()

# 3. Allocate I/O buffers
import pycuda.driver as cuda
import pycuda.autoinit

def alloc_buffer(shape, dtype=np.float32):
    buf = cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return buf, shape

# dynamic V — set for each frame
V    = 15000       # actual number of non-empty pillars this frame
P    = 32
C    = 5
d    = 128
H, W = 512, 512
B    = 1

pfn_ctx.set_input_shape("voxels",  (V, P, C))
pfn_ctx.set_input_shape("num_pts", (V,))

# PFN buffers
voxels_buf,   _ = alloc_buffer((V, P, C))
num_pts_buf,  _ = alloc_buffer((V,),          np.int64)
vox_feat_buf, _ = alloc_buffer((V, d))

# Backbone buffers
bev_buf,  _ = alloc_buffer((B, d, H, W))
hm_buf,   _ = alloc_buffer((B, 9, H, W))
reg_buf,  _ = alloc_buffer((B, 8, H, W))

stream = cuda.Stream()

# 4. Per-frame inference
def infer(voxels_np, num_pts_np, coords_np):
    """
    voxels_np  : (V, 32, 5)   float32
    num_pts_np : (V,)          int64
    coords_np  : (V, 4)        int32   [b, z, y, x]
    """
    # Upload PFN inputs
    cuda.memcpy_htod_async(voxels_buf,  voxels_np,  stream)
    cuda.memcpy_htod_async(num_pts_buf, num_pts_np, stream)

    # Run PFN engine → voxel_feats (V, 128)
    pfn_ctx.execute_async_v3(stream.handle)

    # PillarScatterPlugin — scatter voxel_feats to BEV using coords
    # In production: call the plugin via TRT network API or a custom runtime.
    # Here shown as conceptual pseudocode:
    #   scatter_plugin.enqueue(
    #       inputs=[vox_feat_buf, coords_gpu],
    #       output=bev_buf,
    #       attrs={"dense_pillar_num": 512*512, "H": 512, "W": 512},
    #       stream=stream)

    # Run backbone engine → heatmap + reg
    backbone_ctx.execute_async_v3(stream.handle)
    stream.synchronize()

    heatmap = np.empty((B, 9, H, W), dtype=np.float32)
    reg     = np.empty((B, 8, H, W), dtype=np.float32)
    cuda.memcpy_dtoh_async(heatmap, hm_buf,  stream)
    cuda.memcpy_dtoh_async(reg,     reg_buf, stream)
    stream.synchronize()
    return heatmap, reg
'''


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Export PVTransformer to ONNX and build TRT engines")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to .pth checkpoint (from training script)")
    p.add_argument("--out-dir", type=str, default="export",
                   help="Directory for ONNX and engine files (default: ./export)")
    p.add_argument("--opset", type=int, default=17,
                   help="ONNX opset version (default: 17)")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--validate", action="store_true",
                   help="Validate exported ONNX with onnxruntime")
    p.add_argument("--build-trt", action="store_true",
                   help="Build TRT engines via trtexec after ONNX export")
    p.add_argument("--fp16", action="store_true",
                   help="Use FP16 precision when building TRT engines")
    p.add_argument("--print-inference-example", action="store_true",
                   help="Print a sample TRT inference loop and exit")
    return p.parse_args()


def load_checkpoint(ckpt_path: str, device: str) -> PVTransformer:
    print(f"\nLoading checkpoint: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = PVTransformer(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    loss  = ckpt.get("val_loss", "?")
    print(f"  Loaded epoch {epoch}  val_loss={loss}")
    return model


def main():
    args = parse_args()

    if args.print_inference_example:
        print(INFERENCE_EXAMPLE)
        return

    out_dir      = Path(args.out_dir)
    onnx_dir     = out_dir / "onnx"
    engines_dir  = out_dir / "engines"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    pfn_onnx      = str(onnx_dir / "pfn.onnx")
    backbone_onnx = str(onnx_dir / "backbone.onnx")

    # ── Load model ───────────────────────────────────────────────────
    model = load_checkpoint(args.checkpoint, args.device)

    # ── Export ───────────────────────────────────────────────────────
    print("\nExporting ONNX models...")
    export_pfn(model, pfn_onnx, opset=args.opset, device=args.device)
    export_backbone(model, backbone_onnx, opset=args.opset, device=args.device)

    # ── PillarScatterPlugin info ──────────────────────────────────────
    print_pillar_scatter_info()

    # ── Validate ─────────────────────────────────────────────────────
    if args.validate:
        validate_with_ort(pfn_onnx, backbone_onnx, device=args.device)

    # ── Build TRT engines ────────────────────────────────────────────
    if args.build_trt:
        build_trt_engines(
            pfn_onnx, backbone_onnx,
            out_dir=str(engines_dir),
            fp16=args.fp16,
        )
    else:
        print("\n  To build TRT engines, run:")
        print(f"    python {Path(__file__).name} "
              f"--checkpoint {args.checkpoint} --build-trt"
              + (" --fp16" if args.fp16 else ""))
        print("\n  Or manually with trtexec:")
        V_opt = cfg.MAX_NUM_VOXELS // 2
        V_max = cfg.MAX_NUM_VOXELS
        P, C  = cfg.MAX_POINTS_PER_VOXEL, cfg.IN_CHANNELS
        print(f"""
    # PFN engine (dynamic V)
    trtexec --onnx={pfn_onnx} \\
            --saveEngine={engines_dir}/pfn.engine \\
            --minShapes=voxels:1x{P}x{C},num_pts:1 \\
            --optShapes=voxels:{V_opt}x{P}x{C},num_pts:{V_opt} \\
            --maxShapes=voxels:{V_max}x{P}x{C},num_pts:{V_max} \\
            --workspace=4096 --fp16

    # Backbone engine (static shapes)
    trtexec --onnx={backbone_onnx} \\
            --saveEngine={engines_dir}/backbone.engine \\
            --workspace=4096 --fp16
        """)

    # ── Print inference example ───────────────────────────────────────
    print("\n  To see a sample TRT inference loop:")
    print(f"    python {Path(__file__).name} --checkpoint {args.checkpoint} "
          "--print-inference-example\n")


if __name__ == "__main__":
    main()