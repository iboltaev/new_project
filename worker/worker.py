# -*- coding: utf-8 -*-
"""PyWorker vast.ai serverless (фронт воркера).

vast.ai serverless: клиент спрашивает у автоскейлера маршрут
(POST https://run.vast.ai/route/), получает адрес воркера и сам шлёт запрос
на публичный порт этого воркера. Значит в контейнере должен быть агент,
который:
  * слушает публичный порт воркера (WORKER_PORT из env),
  * проверяет подпись запроса (auth_data),
  * перенаправляет полезную нагрузку в локальный сервер модели,
  * отчитывается автоскейлеру о нагрузке и состоянии.

Это ровно то, что делает PyWorker из пакета vastai (Worker/WorkerConfig).
Наш "сервер модели" - worker/model_server.py: он говорит по старому
протоколу RunPod ({"input": {workflow, images}} -> {"images": [...]}).

Раньше здесь был самодельный aiohttp-воркер на RunPod-протоколе - с
переездом на vast он не работал: run.vast.ai отдавал 404, потому что
ожидал агента нового протокола.
"""

import logging
import os

from vastai import (
    Worker,
    WorkerConfig,
    HandlerConfig,
    BenchmarkConfig,
    LogActionConfig,
)

log = logging.getLogger("stripgame-pyworker")

MODEL_SERVER_PORT = int(os.environ.get("MODEL_SERVER_PORT", "9999"))
MODEL_SERVER_URL = os.environ.get("MODEL_SERVER_URL", "http://127.0.0.1")
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
# Файл-лог, который entrypoint пишет строкой COMFY_READY, когда ComfyUI
# поднялся. По нему PyWorker понимает, что модель готова.
MODEL_LOG_FILE = os.environ.get("MODEL_LOG_FILE", "/tmp/model_ready.log")


def benchmark_payload():
    """Замер для автоскейлера.

    Настоящий рендер тут не нужен: он стоит минуту GPU-времени, а нам
    важно только, чтобы воркер поднялся. Сервер модели на payload с
    "benchmark": true отвечает мгновенно и ничего не рендерит.
    """
    return {"input": {"benchmark": True}}


def main():
    config = WorkerConfig(
        model_server_url=MODEL_SERVER_URL,
        model_server_port=MODEL_SERVER_PORT,
        model_log_file=MODEL_LOG_FILE,
        model_healthcheck_url=COMFY_URL + "/system_stats",
        handlers=[
            HandlerConfig(
                route="/",
                healthcheck=COMFY_URL + "/system_stats",
                # Рендер идёт минуту+, параллельные запросы нам не нужны.
                allow_parallel_requests=False,
                max_queue_time=1800.0,
                workload_calculator=lambda payload: 100.0,
                benchmark_config=BenchmarkConfig(
                    generator=benchmark_payload,
                    runs=2,
                    concurrency=1,
                    do_warmup=True,
                ),
            )
        ],
        log_action_config=LogActionConfig(
            on_load=["COMFY_READY"],
            on_error=["COMFY_FAILED", "Traceback (most recent call last)"],
            on_info=[],
        ),
    )
    log.info(
        "PyWorker: model=%s:%s port=%s",
        MODEL_SERVER_URL,
        MODEL_SERVER_PORT,
        os.environ.get("WORKER_PORT", "?"),
    )
    Worker(config).run()


if __name__ == "__main__":
    main()
