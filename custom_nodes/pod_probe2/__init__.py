"""PodProbe2: найти ComfyUI, controlnet_aux и список controlnet-моделей."""
import os
import subprocess
import sys

OUT = "/runpod-volume/probe2.txt"


class PodProbe2:
    """Ищет ComfyUI/controlnet_aux и доступные controlnet-модели."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "debug"

    def run(self):
        lines = []
        # где живёт ComfyUI
        try:
            r = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True,
                               timeout=30).stdout
            for line in r.split("\n"):
                if "main.py" in line or "ComfyUI" in line:
                    lines.append("PROC: " + line[:160])
        except Exception as exc:  # noqa: BLE001
            lines.append("ps: %s" % exc)

        # каталоги с controlnet_aux / comfy_controlnet
        for root in ("/root", "/app", "/opt", "/usr/src", "/workspace", "/home"):
            if not os.path.isdir(root):
                continue
            try:
                for dirpath, dirnames, _ in os.walk(root):
                    depth = dirpath[len(root):].count(os.sep)
                    if depth > 4:
                        dirnames[:] = []
                        continue
                    for d in list(dirnames):
                        low = d.lower()
                        if "controlnet" in low or "comfyui" in low or "aux" in low:
                            lines.append("DIR: %s" % os.path.join(dirpath, d))
            except Exception as exc:  # noqa: BLE001
                lines.append("walk %s: %s" % (root, exc))

        try:
            r = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True,
                               text=True, timeout=60).stdout
            for line in r.split("\n"):
                low = line.lower()
                if any(k in low for k in ("controlnet", "aux", "transformers", "torch ",
                                          "ultralytics", "opencv")):
                    lines.append("PIP: " + line[:120])
        except Exception as exc:  # noqa: BLE001
            lines.append("pip: %s" % exc)

        for d in ("/runpod-volume/models/controlnet", "/root/ComfyUI/models/controlnet",
                  "/app/ComfyUI/models/controlnet"):
            if os.path.isdir(d):
                lines.append("--- %s" % d)
                for f in sorted(os.listdir(d)):
                    try:
                        sz = os.path.getsize(os.path.join(d, f))
                    except OSError:
                        sz = 0
                    lines.append("   %-60s %.1f МБ" % (f, sz / 1048576.0))

        # доступные class_type с controlnet
        try:
            import nodes
            hit = sorted(n for n in nodes.NODE_CLASS_MAPPINGS if "control" in n.lower())
            lines.append("controlnet-ноды: %s" % hit)
        except Exception as exc:  # noqa: BLE001
            lines.append("nodes: %s" % exc)

        text = "\n".join(lines)
        try:
            with open(OUT, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass

        from PIL import Image as _Image
        from PIL import ImageDraw as _Draw
        import numpy as _np
        import torch as _torch

        img = _Image.new("RGB", (1800, 1200), (18, 18, 22))
        dr = _Draw.Draw(img)
        y = 8
        for line in text.split("\n"):
            dr.text((8, y), line[:150], fill=(230, 230, 230))
            y += 15
            if y > 1190:
                break
        arr = _np.array(img).astype("float32") / 255.0
        return (_torch.from_numpy(arr)[None],)


NODE_CLASS_MAPPINGS = {"PodProbe2": PodProbe2}
NODE_DISPLAY_NAME_MAPPINGS = {"PodProbe2": "Pod Probe 2"}

