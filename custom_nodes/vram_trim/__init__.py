"""VRAMTrim: выгружает из VRAM только текстовый энкодер.

Ставится между кодированием промпта и KSampler: освобождает ~5.8 ГБ, чтобы
генератор (QwenImage, 16 ГБ) сел в VRAM целиком. Без этого ComfyUI грузит
модель частично и таскает блоки между GPU и RAM на каждом шаге сэмплирования.

Отдельный пакет (не зависит от girl_refine), чтобы оптимизация рендера и
правки экспериментальных нод не пересекались.
"""


def _unload_text_encoders():
    try:
        import comfy.model_management as mm
    except Exception:
        return []
    freed = []
    for lm in list(mm.current_loaded_models):
        try:
            cls = type(lm.model.model).__name__
        except Exception:
            continue
        if "TE" in cls or "CLIP" in cls:
            try:
                lm.model_unload()
            except Exception:
                continue
            # После model_unload() модель обязана уйти из списка, иначе
            # is_dead() упадёт на None.real_model().
            try:
                mm.current_loaded_models.remove(lm)
            except ValueError:
                pass
            freed.append(cls)
    if freed:
        try:
            mm.soft_empty_cache()
        except Exception:
            pass
        print(f"[VRAMTrim] выгружены текстовые энкодеры: {freed}", flush=True)
    return freed


class VRAMTrim:
    """Выгружает текстовый энкодер из VRAM и включает HIGH_VRAM.

    Порядок важен: сначала освобождаем ~5.8 ГБ (текстовый энкодер), потом
    переводим ComfyUI в HIGH_VRAM - тогда генератор (16 ГБ) грузится в VRAM
    целиком, а не по частям. Без выгрузки кодировщика HIGH_VRAM дал бы OOM.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "high_vram": ("BOOLEAN", {"default": True}),
                # На карте с 48 ГБ (RTX PRO 5000) UNET 16 ГБ + текстовый
                # энкодер 4.2 ГБ + VAE влезают с запасом - выгружать нечего,
                # а выгрузка заставляет ComfyUI заново грузить энкодер.
                "unload_text_encoder": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "run"
    CATEGORY = "memory"

    @classmethod
    def run(cls, conditioning, high_vram=True, unload_text_encoder=False):
        if unload_text_encoder:
            _unload_text_encoders()
        else:
            print("[VRAMTrim] текстовый энкодер оставляем в VRAM", flush=True)
        if high_vram:
            try:
                import comfy.model_management as mm

                mm.vram_state = mm.VRAMState.HIGH_VRAM
                print("[VRAMTrim] vram_state = HIGH_VRAM", flush=True)
            except Exception as exc:  # noqa: BLE001
                print("[VRAMTrim] не удалось включить HIGH_VRAM:", exc, flush=True)
        return (conditioning,)


NODE_CLASS_MAPPINGS = {"VRAMTrim": VRAMTrim}
NODE_DISPLAY_NAME_MAPPINGS = {"VRAMTrim": "VRAM Trim (выгрузка текстовой модели)"}
