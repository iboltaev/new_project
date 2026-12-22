"""PodProbe: собрать сведения о pod'е (ноды, модели, версии) в файл на томе."""

import os
import sys

OUT = "/runpod-volume/probe.txt"


def _safe(fn, default="?"):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return "ошибка: %s" % str(exc)[:80]


def _listdir(path):
    out = []
    for root, dirs, files in os.walk(path):
        rel = os.path.relpath(root, path)
        if rel.count(os.sep) > 1:
            dirs[:] = []
            continue
        for f in sorted(files):
            p = os.path.join(root, f)
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            out.append("%s  %.1f МБ" % (os.path.join(rel, f).replace("\\", "/"),
                                        sz / 1048576.0))
        if len(out) > 400:
            break
    return out


class PodProbe:
    """Пишет в /runpod-volume/probe.txt сведения о нодах и моделях."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "debug"

    def run(self):
        import importlib.util

        lines = []
        try:
            import comfyui_version
            lines.append("comfyui_version: %s" % comfyui_version.__version__)
        except Exception:
            pass
        lines.append("python: %s" % sys.version.split()[0])

        try:
            import comfy.sd
            lines.append("CLIPType: %s" % [t.name for t in comfy.sd.CLIPType])
        except Exception as exc:
            lines.append("CLIPType: ошибка %s" % exc)

        try:
            import nodes
            names = sorted(nodes.NODE_CLASS_MAPPINGS.keys())
            lines.append("всего нод: %d" % len(names))
            for key in ("zimage", "z_image", "gguf", "clip", "vae", "sampl", "latent"):
                hit = [n for n in names if key in n.lower()]
                lines.append("  [%s] %s" % (key, hit[:14]))
        except Exception as exc:
            lines.append("nodes: ошибка %s" % exc)

        try:
            import comfy.text_encoders.z_image
            lines.append("comfy.text_encoders.z_image: есть")
        except Exception as exc:
            lines.append("comfy.text_encoders.z_image: %s" % exc)

        try:
            import comfy_extras.nodes_zimage
            lines.append("comfy_extras.nodes_zimage: есть")
        except Exception as exc:
            lines.append("comfy_extras.nodes_zimage: %s" % exc)

        for root in ("/workspace/ComfyUI/custom_nodes", "/workspace/ComfyUI/models",
                     "/workspace", "/opt/ComfyUI/custom_nodes"):
            if os.path.isdir(root):
                lines.append("--- %s" % root)
                lines.extend(_listdir(root)[:80])

        for d in ("/runpod-volume/models/unet", "/runpod-volume/models/text_encoders",
                  "/runpod-volume/models/vae", "/runpod-volume/models/clip",
                  "/runpod-volume/models/diffusion_models"):
            if os.path.isdir(d):
                lines.append("--- %s" % d)
                lines.extend(_listdir(d)[:40])

        text = "\n".join(lines)
        try:
            with open(OUT, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as exc:  # noqa: BLE001
            text = "не записал probe.txt: %s" % exc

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


NODE_CLASS_MAPPINGS = {"PodProbe": PodProbe}
NODE_DISPLAY_NAME_MAPPINGS = {"PodProbe": "Pod Probe"}
