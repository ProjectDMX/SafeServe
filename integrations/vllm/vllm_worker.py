"""Importable vLLM worker class combining MISO's MonitoringWorker with SafeServe hooks.

Pass ``worker_cls="integrations.vllm.vllm_worker.SafeServeWorker"`` when constructing
``vllm.LLM`` so every tensor-parallel worker process resolves the same class.
"""
from integrations.vllm.worker import make_worker_class

SafeServeWorker = make_worker_class()

__all__ = ["SafeServeWorker"]
