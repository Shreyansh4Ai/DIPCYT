"""
DIPCYT-X40s — Pretrained Weight Transfer
=========================================
Loads the complete YOLOv5 s/m/l (COCO) backbone, layers 0-9, into TPHYOLOv5PlusPlus,
including BatchNorm running statistics. Only the added transformer block (C3TR)
starts from random weights. Any mismatch raises: a silently random backbone is
much worse than a failed start.
"""

from __future__ import annotations

import pickle
import types
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Dict

import torch

if TYPE_CHECKING:
    from .model import TPHYOLOv5PlusPlus


_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5{variant}.pt"

_LAYERS = {
    "focus.conv": "model.0",
    "pconv1.pconv": "model.1",
    "c3_1": "model.2",
    "pconv2.pconv": "model.3",
    "c3_2": "model.4",
    "conv1": "model.5",
    "c3_3": "model.6",
    "conv2": "model.7",
    "c3_4": "model.8",
    "sppf": "model.9",
}


def _load_yolov5_state_dict(cache_path: Path, variant: str) -> dict:
    if not cache_path.exists():
        print(f"  Downloading yolov5{variant}.pt -> {cache_path} ...")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(f".part{id(cache_path)}")
        urllib.request.urlretrieve(_URL.format(variant=variant), tmp)
        tmp.replace(cache_path)

    # The checkpoint is a pickled model object. Stand-in Module classes are enough to
    # recover its state_dict, so the yolov5 source tree is not needed.
    ckpt = torch.load(cache_path, map_location="cpu", weights_only=False,
                      pickle_module=_stub_pickle())
    return ckpt["model"].float().state_dict()


def _stub_pickle() -> types.ModuleType:
    classes: Dict[tuple, type] = {}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.split(".")[0] in ("models", "utils"):
                return classes.setdefault((module, name), type(name, (torch.nn.Module,), {}))
            return super().find_class(module, name)

    shim = types.ModuleType("yolov5_stub_pickle")
    shim.Unpickler = Unpickler
    shim.load = lambda f, **kw: Unpickler(f, **kw).load()
    return shim


def _stem_to_focus(w6: torch.Tensor) -> torch.Tensor:
    """Rearranges a 6×6 stride-2 kernel (O,3,6,6) into the (O,12,3,3) kernel that follows
    the Focus slicing, giving an identical output."""
    offsets = [(0, 0), (1, 0), (0, 1), (1, 1)]   # (row, col) order used by Focus
    return torch.cat([w6[:, :, a::2, b::2] for a, b in offsets], dim=1).contiguous()


def load_yolov5l_backbone_weights(
    backbone: "TPHYOLOv5PlusPlus",
    cache_path: str | Path = "yolov5s.pt",
    verbose: bool = False,
    variant: str = "s",
) -> Dict[str, int]:
    """Copies YOLOv5 backbone weights into `backbone` (built with frozen_bn=True).
    The historical name is kept for callers; `variant` selects the size."""
    source = _load_yolov5_state_dict(Path(cache_path), variant)
    target = backbone.state_dict()
    loaded = 0

    for key, value in target.items():
        for ours, theirs in _LAYERS.items():
            if key.startswith(ours + "."):
                rest = key[len(ours) + 1:]
                rest = rest.replace("blocks.", "m.").replace("norm.", "bn.")
                src_key = f"{theirs}.{rest}"
                if src_key not in source:
                    raise KeyError(f"YOLOv5{variant} has no {src_key!r} (needed for {key!r})")
                weight = source[src_key]
                if key == "focus.conv.conv.weight":
                    weight = _stem_to_focus(weight)
                if weight.shape != value.shape:
                    raise ValueError(f"Shape mismatch {key}: {tuple(value.shape)} vs "
                                     f"{src_key} {tuple(weight.shape)}")
                target[key] = weight.clone()
                loaded += 1
                break
        else:
            if not key.startswith("c3tr."):
                raise KeyError(f"Backbone tensor {key!r} has no pretrained source")

    backbone.load_state_dict(target)
    total = sum(v.numel() for v in target.values())
    random_ = sum(v.numel() for k, v in target.items() if k.startswith("c3tr."))
    print(f"  [OK] Pretrained YOLOv5{variant} backbone: {loaded} tensors loaded "
          f"({total - random_:,} values); C3TR ({random_:,}) is new")
    return {"loaded": loaded, "new_values": random_}
