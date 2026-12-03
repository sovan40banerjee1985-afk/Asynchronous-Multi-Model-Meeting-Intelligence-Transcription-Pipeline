
# Its job is to ideentify who spoke when in an audio recording


from __future__ import annotations

from pathlib import Path
# Path represents the location of an audio file.

from typing import Any
# Any allows flexible configuration object types.

from app.domain.entities import Turn
# Turn represents a speaker's speaking interval.


# Builds the correct Hugging Face model identifier
def pretrained_id(model_id: str, revision: str) -> str:
    """Add the model revision to its identifier when needed."""

    return f"{model_id}@{revision}" if revision and "@" not in model_id else model_id

    # model_id: Hugging Face model identifier.
    # revision: Specific version of that model.
    #
    # Example:
    # model_id = "pyannote/speaker-diarization"
    # revision = "abcdef123"
    #
    # Result:
    # "pyannote/speaker-diarization@abcdef123"
    #
    # If model_id already contains "@", it is returned unchanged.


class Diarizer:
    """Loads and runs the Pyannote speaker diarization pipeline."""

    # Loads and config the speaker diarization model
    # this performs five operations:
    # 1. Imports PyTorch and Pyannote
    # 2. Retrieves the Hugging Face authentication token
    # 3. Builds the model identifier
    # 4. Downloads or loads the pretrained diarization pipeline
    # 5. Moves the model to the requsted CPU or GPU device
    def __init__(self, cfg: Any, device: str) -> None:
        # cfg: Application configuration.
        # device: Execution device, such as "cpu" or "cuda".

        import torch
        # PyTorch is used to configure the model's execution device.

        from pyannote.audio import Pipeline
        # Pipeline provides the speaker diarization model interface.

        token = cfg.hf_token.get_secret_value() or None
        # Retrieve the Hugging Face access token from configuration.
        # get_secret_value() extracts the actual secret string.
        # If the token is empty, use None.

        name = pretrained_id(
            cfg.diarization_id,
            cfg.diarization_revision
        )
        # Build the model identifier, including its revision if needed.

        try:
            self.pipe = Pipeline.from_pretrained(name, token=token)
            # Load the pretrained diarization pipeline.
            # self.pipe stores the loaded model for later use.

        except TypeError:
            # Compatibility fallback for older pyannote versions.

            self.pipe = Pipeline.from_pretrained(
                name,
                use_auth_token=token
            )
            # Older pyannote 3.x versions use use_auth_token
            # instead of token.

        if self.pipe is None:
            raise RuntimeError(
                "Could not load the diarization pipeline: "
                "accept the model licence on Hugging Face and set HF_TOKEN"
            )
            # Stop execution if the model could not be loaded.
            # The user may need to accept the model licence
            # and configure their Hugging Face token.

        self.pipe.to(torch.device(device))
        # Move the loaded model to the requested execution device.
        # For example, CPU or CUDA GPU.

    # Processes audio and identifies speaker turns
    def diarize(
        self,
        wav: Path,
        num_speakers: int | None
    ) -> list[Turn]:
        """Identify speaker turns in an audio file."""

        out = self.pipe(
            {"audio": str(wav)},
            num_speakers=num_speakers or None
        )
        # Send the audio file to the diarization pipeline.
        #
        # str(wav): Convert Path into a string.
        # num_speakers: Optional expected number of speakers.
        # If the value is 0 or None, pass None.
        #
        # out contains the diarization result.

        annotation = getattr(
            out,
            "speaker_diarization",
            out
        )
        # Some pyannote versions return the annotation directly.
        # Newer versions may wrap it inside speaker_diarization.
        # getattr() handles both output structures.

        return [
            Turn(
                float(seg.start),
                float(seg.end),
                str(spk)
            )
            for seg, _, spk in annotation.itertracks(yield_label=True)
        ]
        # Iterate over all diarization tracks.
        #
        # seg.start = Speaker turn start time.
        # seg.end   = Speaker turn end time.
        # spk       = Speaker label.
        #
        # Convert every track into your application's Turn object.
        # Return a list of speaker turns.
