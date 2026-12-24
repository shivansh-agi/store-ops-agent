"""Run the agent service, optionally with the mock store beside it: ``store-agent --with-store``."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from urllib.parse import urlsplit

import httpx2
import uvicorn

from store_agent.api import create_app
from store_agent.config import Settings
from store_agent.llm import AnthropicLLM
from store_agent.service import AgentService
from store_api.app import create_app as create_store_app


def start_store(url: str) -> None:
    """Serve the mock store on a background thread and wait until it is listening."""
    port = urlsplit(url).port or 8100
    config = uvicorn.Config(create_store_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True, name="mock-store").start()
    for _ in range(100):
        if server.started:
            return
        time.sleep(0.05)
    raise SystemExit(f"the mock store did not start on port {port}; is it already running?")


def main() -> None:
    parser = argparse.ArgumentParser(prog="store-agent", description=__doc__)
    parser.add_argument("--with-store", action="store_true", help="also run the mock store")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    settings = Settings.from_env()
    if args.with_store:
        start_store(settings.store_url)
    service = AgentService(
        llm=AnthropicLLM(settings.model, effort=settings.effort),
        store_client=httpx2.Client(base_url=settings.store_url, timeout=10.0),
        db_path=settings.db_path,
        max_steps=settings.max_steps,
        max_review_rounds=settings.max_review_rounds,
        settle_s=settings.settle_seconds,
    )
    uvicorn.run(create_app(service), host="127.0.0.1", port=settings.port)


if __name__ == "__main__":
    main()
