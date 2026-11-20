"""Check same-process GPU coexistence, not controller latency or model fidelity."""

from importlib.metadata import PackageNotFoundError, distribution, version
import sys

import jax
import mujoco
from mujoco import mjx
import mujoco_warp
import optax
from pytorch_mppi import mppi
import torch
import warp as wp


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The simulation environment requires NVIDIA CUDA")
    wp.init()
    if not wp.get_device("cuda:0").is_cuda:
        raise RuntimeError("Warp CUDA is unavailable")
    value = torch.ones(3, device="cuda:0")
    jax_value = jax.dlpack.from_dlpack(value)
    optimizer = optax.adam(0.03)

    @jax.jit
    def update(x):
        updates, _ = optimizer.update(x, optimizer.init(x), x)
        return optax.apply_updates(x, updates)

    result = update(jax_value)
    if any(device.platform != "gpu" for device in result.devices()):
        raise RuntimeError("JAX computation did not execute on GPU")
    restored = torch.from_dlpack(result)
    if not restored.is_cuda or not torch.allclose(
        restored, torch.full_like(value, 0.97)
    ):
        raise RuntimeError("Torch/JAX GPU handoff or Adam update failed")

    # Importing the libraries together detects loading conflicts, not physics parity.
    for module in (mujoco, mjx, mujoco_warp, mppi):
        print("Imported:", module.__name__)
    for name in (
        "torch",
        "jax",
        "jaxlib",
        "mujoco",
        "mujoco-mjx",
        "mujoco-warp",
        "warp-lang",
        "optax",
        "pytorch-mppi",
    ):
        print(name, version(name))
    for name in ("vlearn", "unitree-sdk2py", "gym"):
        try:
            distribution(name)
        except PackageNotFoundError:
            print("Not installed:", name)
        else:
            raise RuntimeError(f"Unexpected distribution in simulation env: {name}")
    print("Interpreter:", sys.executable)
    print("GPU:", torch.cuda.get_device_name(0), result.devices())
    print("PASS: GPU coexistence and numerical handoff; not a no-transfer profile")


if __name__ == "__main__":
    main()
