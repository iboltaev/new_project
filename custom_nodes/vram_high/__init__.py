"""VRAMHigh: переводит ComfyUI в HIGH_VRAM, чтобы генератор грузился в VRAM целиком.

В отличие от vram_trim, НИЧЕГО не выгружает: текстовый энкодер остаётся в
памяти (при 1 Мп сцены и 0.67 Мп кропов всё влезает впритык).
"""


class VRAMHigh:
    """Включает HIGH_VRAM (conditioning проходит дальше как есть)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "high_vram": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "run"
    CATEGORY = "memory"

    @classmethod
    def run(cls, conditioning, high_vram=True):
        if high_vram:
            try:
                import comfy.model_management as mm

                mm.vram_state = mm.VRAMState.HIGH_VRAM
                print("[VRAMHigh] vram_state = HIGH_VRAM", flush=True)
            except Exception as exc:  # noqa: BLE001
                print("[VRAMHigh] не удалось включить HIGH_VRAM:", exc, flush=True)
        return (conditioning,)


NODE_CLASS_MAPPINGS = {"VRAMHigh": VRAMHigh}
NODE_DISPLAY_NAME_MAPPINGS = {"VRAMHigh": "VRAM High (без выгрузки TE)"}
