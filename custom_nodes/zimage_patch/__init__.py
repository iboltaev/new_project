"""ZImageModelPatch: загрузка Z-Image Fun ControlNet по полному пути.

Стандартный ModelPatchLoader берёт имя файла из закэшированного списка
папки models/model_patches. ComfyUI в pod'е не перезапускается между job'ами,
поэтому файл, скачанный позже, в список не попадает и валидация падает.
Эта нода грузит файл напрямую по пути.
"""

import os

import torch


class ZImageModelPatch:
    """MODEL_PATCH из safetensors (Z-Image Fun ControlNet / Qwen-style CN)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {
                    "default": "/runpod-volume/models/model_patches/"
                               "Z-Image-Turbo-Fun-Controlnet-Tile-2.1-lite-2601-8steps.safetensors",
                    "multiline": False,
                }),
            },
        }

    RETURN_TYPES = ("MODEL_PATCH",)
    FUNCTION = "run"
    CATEGORY = "model/loaders"

    def run(self, path):
        import comfy.model_management
        import comfy.ops
        import comfy.utils
        from comfy_extras.nodes_model_patch import z_image_convert

        path = path.strip()
        if not os.path.isfile(path):
            raise FileNotFoundError("ZImageModelPatch: нет файла %s" % path)

        sd, metadata = comfy.utils.load_torch_file(path, safe_load=True,
                                                  return_metadata=True)
        dtype = comfy.utils.weight_dtype(sd)
        device = comfy.model_management.unet_offload_device()

        if "control_all_x_embedder.2-1.weight" in sd:   # alipai z image fun cn
            sd = z_image_convert(sd)
            config = {}
            if "control_layers.4.adaLN_modulation.0.weight" not in sd:
                config["n_control_layers"] = 3
                config["additional_in_dim"] = 17
                config["refiner_control"] = True
            if "control_layers.14.adaLN_modulation.0.weight" in sd:
                config["n_control_layers"] = 15
                config["additional_in_dim"] = 17
                config["refiner_control"] = True
            import comfy.ldm.lumina.controlnet
            model = comfy.ldm.lumina.controlnet.ZImage_Control(
                device=device, dtype=dtype, operations=comfy.ops.manual_cast, **config)
        elif "controlnet_blocks.0.y_rms.weight" in sd:
            from comfy_extras.nodes_model_patch import QwenImageBlockWiseControlNet
            additional_in_dim = sd["img_in.weight"].shape[1] - 64
            model = QwenImageBlockWiseControlNet(
                additional_in_dim=additional_in_dim, device=device, dtype=dtype,
                operations=comfy.ops.manual_cast)
        else:
            raise ValueError("ZImageModelPatch: неизвестный формат model patch: %s"
                             % path)

        model_patcher = comfy.model_patcher.CoreModelPatcher(
            model, load_device=device,
            offload_device=comfy.model_management.unet_offload_device())
        model.load_state_dict(sd, assign=model_patcher.is_dynamic())
        return (model_patcher,)


NODE_CLASS_MAPPINGS = {"ZImageModelPatch": ZImageModelPatch}
NODE_DISPLAY_NAME_MAPPINGS = {"ZImageModelPatch": "Load Z-Image Model Patch (by path)"}
