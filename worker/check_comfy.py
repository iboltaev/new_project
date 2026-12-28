#!/usr/bin/env python3
"""Проверка, что ComfyUI отвечает.

Почему отдельный скрипт, а не curl (28.12): в образе runpod/worker-comfyui
curl нет, и проверка "curl -sf .../system_stats" молча падала все 10 минут
ожидания, хотя ComfyUI поднимался за 30 секунд. Плюс в ComfyUI 0.34 путь
/system_stats уехал под /api - проверяем оба.
"""

import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188"
PATHS = ("/system_stats", "/api/system_stats")


def main():
    base = BASE.rstrip("/")
    for path in PATHS:
        try:
            with urllib.request.urlopen(base + path, timeout=5) as r:
                if 200 <= r.status < 300:
                    print("ComfyUI готов: %s%s -> %s" % (base, path, r.status))
                    return 0
        except Exception as exc:  # noqa: BLE001
            print("проба %s%s не прошла: %s" % (base, path, exc))
    return 1


if __name__ == "__main__":
    sys.exit(main())
