# Runs GVHMR's demo (tools/demo/demo.py) on the CPU, for machines without an NVIDIA GPU: the same
# preprocessing (YOLO tracking, ViTPose, HMR2 features) and prediction, writing the same
# outputs/demo/<video>/hmr4d_results.pt, but without the preview renders (they need a CUDA build of
# pytorch3d). Only pytorch3d's pure-Python rotation helpers (pytorch3d.transforms) must be importable.
#
# Run it from the GVHMR checkout with its Python environment, with the demo's arguments:
#   cd ~/opt/GVHMR && .venv/bin/python <pelota-files>/tools/mocap/gvhmr_cpu.py --video clip.mp4 -s
#
# Slow: expect a few seconds per video frame (ViTPose-H and the HMR2 ViT-H run on every frame).

import sys
import types
from pathlib import Path

import torch

# Everything runs on the CPU: moving a tensor or module to "the GPU" leaves it where it is.
torch.Tensor.cuda = lambda self, *args, **kwargs: self
torch.nn.Module.cuda = lambda self, *args, **kwargs: self
# Lightning modules have their own.
from lightning_fabric.utilities.device_dtype_mixin import _DeviceDtypeModuleMixin  # noqa: E402

_DeviceDtypeModuleMixin.cuda = lambda self, *args, **kwargs: self
torch.cuda.get_device_name = lambda *args, **kwargs: "cpu"
torch.cuda.get_device_properties = lambda *args, **kwargs: "cpu"
torch.cuda.synchronize = lambda *args, **kwargs: None
torch.set_num_threads(max(1, torch.get_num_threads()))

# The two ViT-H checkpoints (2.5 GB each) are mapped from the disk and their tensors used as they
# are. Read and copied into the models, they need over 5 GB, which kills the run on a small machine.
_load = torch.load
_load_state_dict = torch.nn.Module.load_state_dict


def _load_mapped(file, *args, **kwargs):
    if str(file).endswith((".pth", ".ckpt")):
        return _load(str(file), "cpu", mmap=True)
    return _load(file, *args, **kwargs)


def _assign_state_dict(self, state_dict, strict=True, assign=True):
    return _load_state_dict(self, state_dict, strict=strict, assign=assign)


torch.load = _load_mapped
torch.nn.Module.load_state_dict = _assign_state_dict

# The preview renderer needs pytorch3d's compiled rasterizer: stand-ins that are never called.
renderer = types.ModuleType("hmr4d.utils.vis.renderer")
for name in ("Renderer", "get_global_cameras_static", "get_ground_params_from_points"):
    setattr(renderer, name, None)
sys.modules["hmr4d.utils.vis.renderer"] = renderer
# Compiled pytorch3d parts that are imported, but not used by the prediction.
for name in ("pytorch3d.ops", "pytorch3d.ops.knn", "pytorch3d.renderer", "pytorch3d.structures"):
    sys.modules[name] = types.ModuleType(name)

# YOLO tracks on the CPU.
from ultralytics import YOLO  # noqa: E402

_track = YOLO.track
YOLO.track = lambda self, *args, **kwargs: _track(self, *args, **{**kwargs, "device": "cpu"})

# The demo without its renders: runs it as a module whose render steps do nothing.
demo_path = Path("tools/demo/demo.py")
source = demo_path.read_text()
source = source.replace("    render_incam(cfg)\n", "").replace("    render_global(cfg)\n", "")
main = source.index('    if not Path(paths.incam_global_horiz_video).exists():')
source = source[:main]
sys.path.insert(0, ".")
sys.argv = [str(demo_path)] + sys.argv[1:]
code = compile(source, str(demo_path), "exec")
exec(code, {"__name__": "__main__", "__file__": str(demo_path)})
print("hmr4d_results written")
