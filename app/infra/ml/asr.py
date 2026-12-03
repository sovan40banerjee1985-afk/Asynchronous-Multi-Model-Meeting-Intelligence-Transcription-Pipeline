
"""Speech-to-text with faster-whisper: word timestamps and per-word probabilities, decoded lazily."""

from __future__ import annotations

from collections.abc import Iterator
# Iterator represents a sequence of values produced one at a time.

from pathlib import Path
# Path represents the location of an audio file.

from typing import Any
# Any allows flexible configuration object types.

from app.domain.entities import Word
# Word is your project's data structure for an individual recognised word.

# its job is to take an audio file and convert speech into individual words with timestamps and confident probalities

class WhisperAsr:
    """Wrapper around Faster-Whisper for speech recognition."""


    # Loads and config the Whisper speech recognition model
    def __init__(self, cfg: Any, device: str) -> None:
        # cfg: application configuration containing Whisper settings.
        # device: where the model will run, such as "cpu" or "cuda".

        from faster_whisper import WhisperModel
        # Import WhisperModel only when this class is initialized.
        # This avoids loading the library when it is not needed.

        kwargs: dict[str, Any] = {}
        # Additional optional model configuration arguments.

        if cfg.whisper_revision:
            kwargs["revision"] = cfg.whisper_revision
            # If a specific model revision is configured,
            # pass it to WhisperModel.

        self.model = WhisperModel(
            cfg.whisper_model,
            # Model name or model identifier from configuration.

            device=device,
            # Choose CPU or CUDA for model execution.

            compute_type="float16" if device == "cuda" else "int8",
            # CUDA: use float16 precision.
            # CPU: use int8 quantization.

            **kwargs
            # Unpack optional arguments, such as model revision.
        )
        # Store the initialized model on the object.
        # Other methods can access it through self.model.

    # Processes audio and yields recognised words
    def transcribe(
        self,
        wav: Path,
        *,
        language: str | None,
    ) -> Iterator[Word]:
        """Yield recognised words one at a time."""

        segments, _info = self.model.transcribe(
            str(wav),
            # Convert the Path object into a string for the library.

            language=language,
            # Specify the audio language, or None for automatic detection.

            word_timestamps=True,
            # Request individual word timestamps.

            vad_filter=True,
            # Enable voice activity detection to filter out silence.

            beam_size=5,
            # Use beam search with a search width of five.

            condition_on_previous_text=False,
            # Do not condition decoding on previous text.
            # Helps avoid runaway repetition on long recordings.
        )
        # Returns a segment iterator and transcription information.
        # Actual decoding is lazy: it happens as segments are consumed.

        for seg in segments:
            # Process each decoded audio segment.

            if (
                seg.no_speech_prob is not None
                and seg.no_speech_prob > 0.8
                and (seg.avg_logprob or 0) < -1.0
            ):
                continue
                # Skip segments that look like silence hallucinations.
                # High no-speech probability and poor average log probability
                # indicate that the segment may be unreliable.

            for w in seg.words or []:
                # Iterate through individual words in this segment.
                # If no word timestamps are available, use an empty list.

                yield Word(
                    float(w.start),
                    # Word start timestamp in seconds.

                    float(w.end),
                    # Word end timestamp in seconds.

                    w.word,
                    # Recognised word text.

                    float(w.probability),
                    # Model confidence probability for this word.
                )
                # yield returns one Word at a time instead of building
                # and returning a complete list.
