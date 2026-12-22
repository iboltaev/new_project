"""PodProbe3: откуда ComfyUI реально грузит наши ноды."""
import os
import sys

OUT = "/runpod-volume/probe3.txt"


class PodProbe3:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "debug"

    def run(self):
        lines = []
        for p in ("/comfyui/custom_nodes", "/runpod-volume/custom_nodes"):
            lines.append("%s exists=%s real=%s" % (
                p, os.path.exists(p), os.path.realpath(p) if os.path.exists(p) else "-"))
            if os.path.isdir(p):
                try:
                    for f in sorted(os.listdir(p))[:40]:
                        fp = os.path.join(p, f)
                        if os.path.isdir(fp):
                            lines.append("   DIR %s" % f)
                            try:
                                for ff in sorted(os.listdir(fp))[:8]:
                                    lines.append("      %s  %d байт  mtime=%s" % (
                                        ff, os.path.getsize(os.path.join(fp, ff)),
                                        os.path.getmtime(os.path.join(fp, ff))))
                            except OSError:
                                pass
                except OSError as exc:
                    lines.append("   listdir: %s" % exc)

        for mod in list(sys.modules.keys()):
            if "girl_refine" in mod or "zimage" in mod or "pod_probe" in mod:
                m = sys.modules[mod]
                lines.append("MODULE %s -> %s" % (mod, getattr(m, "__file__", "?")))
        try:
            import nodes
            for name in ("GirlRefineZ", "GirlRefine", "ZImageModelPatch"):
                n = nodes.NODE_CLASS_MAPPINGS.get(name)
                lines.append("NODE %s -> %s" % (name, n))
                if n is not None:
                    try:
                        lines.append("   inputs: %s" % sorted(n.INPUT_TYPES()["required"].keys()))
                    except Exception as exc:
                        lines.append("   inputs: ошибка %s" % exc)
        except Exception as exc:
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


NODE_CLASS_MAPPINGS = {"PodProbe3": PodProbe3}
NODE_DISPLAY_NAME_MAPPINGS = {"PodProbe3": "Pod Probe 3"}
