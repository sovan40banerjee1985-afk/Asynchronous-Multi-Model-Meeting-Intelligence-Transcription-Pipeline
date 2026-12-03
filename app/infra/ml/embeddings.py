
# this generating speaker embeddings from audio excerpts

# simple terms:
# 1. The diarizer identifies when each speaker talks
# 2. The embedder extracts a numerical representation of how each speaker sounds
# 3. That representation can later be compared with know voice samples to identify speakers

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.infra.ml.diarization import pretrained_id


class Embedder:
    def __init__(self, cfg: Any, device: str) -> None:
        # Import PyTorch only when this class is initialized.
        import torch

        # Inference runs a pretrained audio model.
        # Model loads the pretrained speaker-embedding model.
        from pyannote.audio import Inference, Model

        # Retrieve the Hugging Face access token from configuration.
        # If the token is empty, use None.
        token = cfg.hf_token.get_secret_value() or None

        # Construct the model ID with its revision, if configured.
        name = pretrained_id(
            cfg.embedding_id,
            cfg.embedding_revision
        )

        try:
            # Load the pretrained embedding model using the newer API.
            model = Model.from_pretrained(name, token=token)

        except TypeError:
            # Compatibility fallback for older pyannote versions.
            model = Model.from_pretrained(
                name,
                use_auth_token=token
            )

        # Create an inference object.
        # window="whole" means process the entire supplied audio crop
        # as one window to generate one embedding.
        self.inference = Inference(model, window="whole")

        # Move the inference model to the selected device (CPU or GPU).
        self.inference.to(torch.device(device))

    def embed_crop(
        self,
        wav: Path,
        start: float,
        end: float
    ) -> np.ndarray:

        # Segment represents the audio time range to extract.
        from pyannote.core import Segment

        # Generate an embedding for only the requested audio excerpt.
        # Convert the result into a NumPy array and flatten it.
        return np.asarray(
            self.inference.crop(
                str(wav),
                Segment(start, end)
            )
        ).reshape(-1)