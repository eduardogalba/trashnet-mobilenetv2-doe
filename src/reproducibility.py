from __future__ import annotations

import os
import random
import numpy as np
import tensorflow as tf


def configure_reproducibility(seed: int, deterministic_ops: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic_ops:
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if deterministic_ops:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as exc:
            print(f"Warning: deterministic TensorFlow operations could not be enabled: {exc}")


def configure_gpu_memory_growth() -> list[tf.config.PhysicalDevice]:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            raise RuntimeError("GPU memory growth must be configured before GPU initialization") from exc
    return gpus
