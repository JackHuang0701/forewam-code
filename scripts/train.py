import os
from contextlib import nullcontext

import hydra
from omegaconf import DictConfig
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastwam.runtime import run_training
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    sdpa_backend = os.environ.get("FASTWAM_SDPA_BACKEND", "auto")
    if sdpa_backend not in {"auto", "math"}:
        raise ValueError("FASTWAM_SDPA_BACKEND must be 'auto' or 'math'.")
    expected_world_size = os.environ.get("FASTWAM_EXPECTED_WORLD_SIZE")
    if expected_world_size is not None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size != int(expected_world_size):
            raise RuntimeError(
                f"Launcher WORLD_SIZE={world_size}, expected {expected_world_size}. "
                "Refusing to train: check the multi-node launcher and rendezvous."
            )
        global_batch = world_size * int(cfg.batch_size) * int(cfg.gradient_accumulation_steps)
        expected_batch = os.environ.get("FASTWAM_EXPECTED_GLOBAL_BATCH_SIZE")
        if expected_batch is not None and global_batch != int(expected_batch):
            raise RuntimeError(f"Launcher global batch={global_batch}, expected {expected_batch}.")
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"LAUNCH_ENV_OK WORLD_SIZE={world_size} global_batch={global_batch}", flush=True)
    # Keep the selection active for forward, backward and checkpoint recomputation.
    # Math SDPA bypasses fused kernels without changing masks or model precision.
    attention_context = sdpa_kernel(SDPBackend.MATH) if sdpa_backend == "math" else nullcontext()
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"SDPA_BACKEND={sdpa_backend}", flush=True)
    with attention_context:
        run_training(cfg)


if __name__ == "__main__":
    main()
