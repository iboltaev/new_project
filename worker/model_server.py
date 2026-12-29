# -*- coding: utf-8 -*-
"""Локальный HTTP-сервер модели (внутри контейнера).

Это "model server" для PyWorker vast.ai: сам PyWorker (worker.py) слушает
публичный порт воркера, а этот сервер - локальный, на 127.0.0.1. PyWorker
перенаправляет в него запрос и возвращает ответ клиенту.

Протокол прежний, как на RunPod: тело {"input": {workflow, images}},
ответ {"images": [{name, image(base64)}], "debug": {...}}.
"""

import base64
import binascii
import json
import os
import sys
import time
import uuid

COMFY_DIR = os.environ.get("COMFY_DIR", "/comfyui")
INPUT_DIR = os.path.join(COMFY_DIR, "input")
OUTPUT_DIR = os.path.join(COMFY_DIR, "output")
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
MODEL_SERVER_PORT = int(os.environ.get("MODEL_SERVER_PORT", "9999"))


def _log(msg):
    sys.stdout.write("[model-server] %s\n" % msg)
    sys.stdout.flush()


def _ensure_comfy():
    """Поднимает ComfyUI, если он ещё не отвечает.

    Проверяем оба пути: в ComfyUI 0.34 /system_stats deprecated и уехал
    под /api (28.12).
    """
    import urllib.request
    paths = ("/system_stats", "/api/system_stats")
    for _ in range(180):
        for path in paths:
            try:
                with urllib.request.urlopen(COMFY_URL + path, timeout=3) as r:
                    if 200 <= r.status < 300:
                        return True
            except Exception:
                pass
        time.sleep(2)
    return False


def _save_input(images):
    """Кладёт картинки из запроса в input/, возвращает имена файлов."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    names = []
    for item in images or []:
        raw = item.get("image") or ""
        if not raw:
            continue
        if raw.startswith("data:"):
            raw = raw.split(",", 1)[-1]
        try:
            blob = base64.b64decode(raw)
        except (binascii.Error, ValueError):
            continue
        name = item.get("name") or ("input_%s.png" % uuid.uuid4().hex[:8])
        if not name.lower().endswith(".png"):
            name = os.path.splitext(name)[0] + ".png"
        with open(os.path.join(INPUT_DIR, name), "wb") as f:
            f.write(blob)
        names.append(name)
    return names


def _queue(workflow):
    """Кладёт граф в очередь ComfyUI, возвращает prompt_id."""
    import urllib.request
    body = json.dumps({"prompt": workflow, "client_id": uuid.uuid4().hex}).encode("utf-8")
    req = urllib.request.Request(
        COMFY_URL + "/prompt", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode()).get("prompt_id")


def _wait(prompt_id, timeout=1800):
    """Ждёт завершения и возвращает список файлов результата."""
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                COMFY_URL + "/history/" + prompt_id, timeout=20
            ) as r:
                hist = json.loads(r.read().decode())
        except Exception:
            time.sleep(2)
            continue
        item = hist.get(prompt_id)
        if item:
            outs = item.get("outputs") or {}
            files = []
            for node_out in outs.values():
                for im in node_out.get("images") or []:
                    fn = im.get("filename")
                    if fn:
                        files.append(fn)
            if files:
                return files
        time.sleep(2)
    return []


def _read_output(name):
    """Отдаёт файл результата как base64."""
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _collect_debug(max_bytes=6 * 1024 * 1024, tag=None):
    """Отладочные файлы ноды: лог выравнивания и кропы ТОЛЬКО текущего кадра.

    Раньше отдавалась вся папка DBG_DIR, и ответ накапливался от кадра к
    кадру: порт-форвард vast рвал тело после ~12 МБ, поэтому замер вставал
    на третьем кадре. Теперь по тегу (имя кадра) берём только его
    подкаталог и только его строки из align_log.jsonl.
    """
    out = {}
    log = os.environ.get("ALIGN_LOG", "/tmp/align_log.jsonl")
    try:
        if os.path.isfile(log):
            if tag or os.path.getsize(log) <= max_bytes:
                with open(log, "rb") as f:
                    raw = f.read().decode("utf-8", "replace")
                if tag:
                    keep = []
                    for line in raw.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if str(rec.get("tag") or "") == str(tag):
                            keep.append(line)
                    raw = "\n".join(keep)
                out["align_log.jsonl"] = base64.b64encode(raw.encode("utf-8")).decode("ascii")
    except Exception:
        pass
    root_base = os.environ.get("DBG_DIR", "/tmp/cropsqmask")
    base = root_base
    if tag:
        safe = os.path.basename(str(tag).replace("\\", "/").strip())
        if safe and safe not in (".", ".."):
            base = os.path.join(root_base, safe)
    for root, _dirs, files in os.walk(base):
        for fn in files:
            full = os.path.join(root, fn)
            try:
                if os.path.getsize(full) > max_bytes:
                    continue
                with open(full, "rb") as f:
                    blob = base64.b64encode(f.read()).decode("ascii")
                rel = os.path.relpath(full, root_base).replace(os.sep, "/")
                out[rel] = blob
            except Exception:
                pass
    return out


def handle(payload):
    """Один запрос: workflow + images -> {images: [...]}."""
    payload = payload or {}
    data = payload.get("input") or payload
    workflow = data.get("workflow") or {}
    images = data.get("images") or []

    # Прогон-бенчмарк PyWorker: настоящий рендер не нужен, нужен замер
    # задержки. Отдаём пустой ответ мгновенно.
    if data.get("benchmark"):
        return {"images": [], "benchmark": True}

    if not workflow:
        return {"error": "нет workflow в запросе"}

    names = _save_input(images)
    node4 = workflow.get("4") or {}
    inputs4 = node4.get("inputs") or {}
    if names and inputs4.get("image"):
        inputs4["image"] = names[0]

    if not _ensure_comfy():
        return {"error": "ComfyUI не поднялся"}
    try:
        pid = _queue(workflow)
    except Exception as exc:
        return {"error": "не поставили в очередь: %s" % exc}
    _log("prompt_id=%s" % pid)
    files = _wait(pid)
    out = []
    for fn in files:
        b64 = _read_output(fn)
        if b64:
            out.append({"name": fn, "image": b64})
    if not out:
        return {"error": "пустой результат"}
    # Тег кадра: по нему отдаем только его отладочные файлы.
    tag = ""
    for _nid, _node in workflow.items():
        if isinstance(_node, dict) and _node.get("class_type") == "GirlRefinePlain":
            tag = str((_node.get("inputs") or {}).get("tag") or "")
            break
    # Отладочные файлы ноды - отдельным ключом, картинка остаётся в images.
    try:
        debug = _collect_debug(tag=tag or None)
    except Exception:
        debug = {}
    return {"images": out, "debug": debug}


def main():
    from aiohttp import web

    app = web.Application(client_max_size=0)

    async def route(request):
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        result = handle(payload)
        return web.json_response(result)

    async def health(request):
        return web.json_response({"ok": True})

    app.router.add_post("/", route)
    app.router.add_get("/health", health)
    _log("слушаем 127.0.0.1:%d" % MODEL_SERVER_PORT)
    web.run_app(app, host="127.0.0.1", port=MODEL_SERVER_PORT)


if __name__ == "__main__":
    main()
