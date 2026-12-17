"""Lazy model registry: versions, health and GPU memory. Nothing heavy is imported until first use."""
from __future__ import annotations

# Central manager for all machine-learning models 

# it manages the ASR, diarization , speaker embedding and LLM models . instead of loading every model whenever the application starts, it loads each model only when it is first needed.
# it also tracks model versions , checks GPU memory , performs a self-test and provides health information
"""Lazy model registry: versions, health and GPU memory.
Nothing heavy is imported until first use.
"""

import contextlib
import importlib.metadata as md
import logging
import threading
from typing import Any

from app.core import metrics

# Create a logger for recording model loading and other events.
log = logging.getLogger(__name__)



# Gets the installed version of a Python package
def _ver(pkg: str) -> str | None:
    """Return the installed version of a package."""
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


class ModelRegistry:
    # Init the registry and its model cache
    def __init__(self, cfg: Any) -> None:
        # Store application/model configuration.
        self.cfg = cfg

        # Lock prevents multiple threads from loading the same model simultaneously.
        self._lock = threading.Lock()

        # Stores already-loaded models.
        # Example: {"asr": WhisperAsr instance, "llm": Llm instance}
        self._models: dict[str, Any] = {}

        # Stores the selected execution device.
        # Initially unknown.
        self._device: str | None = None

    # Detects or returns CPU/GPU selection
    @property
    def device(self) -> str:
        # If device has already been selected, reuse it.
        if self._device is None:

            # Use explicitly configured device if it isn't "auto".
            if self.cfg.device != "auto":
                self._device = self.cfg.device

            else:
                # Automatically detect GPU availability.
                import torch

                self._device = (
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

        return self._device


    # Loads a model once and caches it
    def _get(self, name: str, factory: Any) -> Any:
        # Check whether the model is already loaded.
        if name not in self._models:

            # Acquire lock to prevent concurrent duplicate loading.
            with self._lock:

                # Double-check after acquiring the lock.
                if name not in self._models:

                    # Record which model is being loaded and on which device.
                    log.info(
                        "loading model",
                        extra={"model": name, "device": self.device}
                    )

                    # Create the model and store its instance.
                    self._models[name] = factory(
                        self.cfg,
                        self.device
                    )

                    # Update Prometheus metric indicating successful loading.
                    metrics.MODEL_LOADED.labels(name).set(1)

        # Return the existing or newly created model.
        return self._models[name]


    # Return the whisper ASR model
    def asr(self) -> Any:
        # Import ASR class only when ASR is requested.
        from app.infra.ml.asr import WhisperAsr

        return self._get("asr", WhisperAsr)

    # Returns the pyaanote diarization model
    def diarizer(self) -> Any:
        # Import diarization class only when requested.
        from app.infra.ml.diarization import Diarizer

        return self._get("diarizer", Diarizer)

    # Returns the speaker embedding model
    def embedder(self) -> Any:
        # Import embedding class only when requested.
        from app.infra.ml.embeddings import Embedder

        return self._get("embedder", Embedder)

    # Returns the language model
    def llm(self) -> Any:
        # Import only the selected hosted provider when minutes generation is used.
        if self.cfg.llm_provider == "groq":
            from app.infra.ml.groq_llm import GroqLlm
            provider = GroqLlm
        elif self.cfg.llm_provider == "gemini":
            from app.infra.ml.llm import Llm
            provider = Llm
        else:  # protects callers passing an unvalidated settings-like object
            raise ValueError(f"Unsupported LLM provider: {self.cfg.llm_provider}")
        return self._get("llm", provider)

    # Returns the optional independent claim judge, or None when it is switched off
    def judge(self) -> Any:
        if getattr(self.cfg, "faithfulness_judge", "off") != "nli":
            return None
        from app.infra.ml.nli_judge import NliJudge

        return self._get("judge", NliJudge)

    # Preload local models; the hosted Gemini model is only called by jobs.
    def preload(self) -> None:
        for load in (
            self.diarizer,
            self.embedder,
            self.asr,
        ):
            load()
        try:
            self.judge()  # optional: a failure here must not stop the worker; jobs fall back to rules only
        except Exception:
            log.warning("claim judge could not be preloaded; using rule-based validation only", exc_info=True)

    # Reports model and library versions
    def versions(self) -> dict[str, Any]:
        # Access configuration.
        c = self.cfg

        # Return model IDs, revisions, matching settings and library versions.
        return {
            "whisper": f"{c.whisper_model}@{c.whisper_revision or 'latest'}",
            "llm": (
                c.groq_model if c.llm_provider == "groq" else c.gemini_model
            ),
            "diarization": f"{c.diarization_id}@{c.diarization_revision or 'latest'}",
            "embedding": f"{c.embedding_id}@{c.embedding_revision or 'latest'}",

            "match_threshold": c.match_threshold,
            "match_margin": c.match_margin,

            "libs": {
                k: _ver(k)
                for k in (
                    "faster-whisper",
                    "torch",
                    "transformers",
                    "pyannote.audio"
                )
            },
        }

    # Measures GPU memory usage
    def gpu_memory(self) -> tuple[int, int] | None:
        # If the selected device is CPU, GPU memory isn't relevant.
        if self._device not in (None, "cuda"):
            return None

        try:
            import torch

            # Check whether CUDA is available.
            if not torch.cuda.is_available():
                return None

            # Get free and total GPU memory in bytes.
            free, total = torch.cuda.mem_get_info()

            # Return used GPU memory and total GPU memory.
            return total - free, total

        except Exception:
            # GPU monitoring is best-effort.
            return None

    # Reports loaded models , device and GPU memory
    def health(self) -> dict[str, Any]:
        # Retrieve GPU memory information.
        mem = self.gpu_memory()

        # Update GPU memory metrics if information is available.
        if mem:
            metrics.GPU_MEM_USED.set(mem[0])
            metrics.GPU_MEM_TOTAL.set(mem[1])

        # Return health information.
        return {
            "device": self._device,
            "loaded": sorted(self._models),
            "gpu_memory": {
                "used": mem[0],
                "total": mem[1]
            } if mem else None
        }

    # Attempts to release unused CUDA cache
    def free_cuda_cache(self) -> None:
        # Ignore cleanup errors so they don't hide the original application error.
        with contextlib.suppress(Exception):
            import torch

            # Release unused cached CUDA memory if GPU is available.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
