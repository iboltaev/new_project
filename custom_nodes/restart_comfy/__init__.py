"""RestartComfy: перезапуск ComfyUI в pod'е (подхват новых custom_nodes)."""
import os
import signal


class RestartComfy:
    """Убивает процесс ComfyUI - worker поднимает его заново."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "debug"

    def run(self):
        import numpy as np
        import torch
        from PIL import Image as _Image

        print("[RestartComfy] убиваю процесс ComfyUI (pid %d)" % os.getpid(), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
        arr = np.zeros((8, 8, 3), dtype="float32")
        return (torch.from_numpy(arr)[None],)


NODE_CLASS_MAPPINGS = {"RestartComfy": RestartComfy}
NODE_DISPLAY_NAME_MAPPINGS = {"RestartComfy": "Restart ComfyUI"}
