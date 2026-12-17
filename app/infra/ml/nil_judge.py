"""Independent claim judge: a small natural-language-inference model, separate from the minutes-generating LLM.

Premise = a transcript excerpt, hypothesis = one claim from the minutes. The model never sees the generated minutes as
evidence and never shares weights, prompts or output with the generator, so it cannot grade its own work.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def verdict_from_probs(probs: Mapping[str, float], threshold: float) -> str:
    """Map NLI label probabilities to a verdict. Anything short of `threshold` is "neutral" (no opinion)."""
    by_label = {k.lower(): v for k, v in probs.items()}
    if by_label.get("entailment", 0.0) >= threshold:
        return "entails"
    if by_label.get("contradiction", 0.0) >= threshold:
        return "contradicts"
    return "neutral"


class NliJudge:
    """Loads once per worker (via ModelRegistry) and is called from check(), wrapped in a GuardedJudge."""

    def __init__(self, cfg: Any, device: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._threshold = float(cfg.faithfulness_judge_threshold)
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.faithfulness_judge_model)
        self._model = AutoModelForSequenceClassification.from_pretrained(cfg.faithfulness_judge_model)
        self._model.to(device)
        self._model.eval()

    def __call__(self, claim: str, evidence: str) -> str:
        enc = self._tokenizer(evidence, claim, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with self._torch.no_grad():
            logits = self._model(**enc).logits[0]
        probs = self._torch.softmax(logits, dim=-1).tolist()
        labels = self._model.config.id2label
        return verdict_from_probs({labels[i]: p for i, p in enumerate(probs)}, self._threshold)
