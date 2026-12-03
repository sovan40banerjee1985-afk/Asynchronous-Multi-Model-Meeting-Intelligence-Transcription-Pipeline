from __future__ import annotations

from collections.abc import Callable
from typing import Any


# loading a Large Language Model , counting tokens, and generating text from conversations
# this one generates meeting minutes or summaries from transcript information

class Llm:

    # Loads the LLM and tokenizer
    def __init__(self, cfg: Any, device: str) -> None:
        # Import PyTorch and Hugging Face model utilities.
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig
        )

        # Retrieve the Hugging Face access token.
        token = cfg.hf_token.get_secret_value() or None

        # Get the model revision, or None if not configured.
        rev = cfg.llm_revision or None

        # Load the tokenizer associated with the selected LLM.
        self.tok = AutoTokenizer.from_pretrained(
            cfg.llm_id,
            revision=rev,
            token=token
        )

        # Arguments used when loading the language model.
        kwargs: dict[str, Any] = {
            "revision": rev,
            "token": token
        }

        # Apply GPU-specific configuration.
        if device == "cuda":
            # Automatically distribute model layers across available GPUs.
            kwargs["device_map"] = "auto"

            if cfg.llm_4bit:
                # Load the model using 4-bit quantization.
                # This reduces GPU memory consumption.
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
            else:
                # Use half-precision floating-point weights.
                kwargs["torch_dtype"] = torch.float16

        # Load the actual causal language model.
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.llm_id,
            **kwargs
        )

        # Set the model to evaluation mode.
        self.model.eval()

    # Counts tokens in text
    def count_tokens(self, text: str) -> int:
        # Convert text into token IDs and return the token count.
        return len(
            self.tok.encode(
                text,
                add_special_tokens=False
            )
        )


    # Generates text using the LLM
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        on_token: Callable[[int], None] | None = None
    ) -> str:

        # Import generation utilities.
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        # Convert conversation messages into the model's chat format.
        # Also convert them into tensors ready for model input.
        inputs = self.tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)

        # Record how many tokens belong to the input prompt.
        n_in = inputs["input_ids"].shape[1]

        # Custom stopping callback.
        class _Hook(StoppingCriteria):
            def __call__(
                self,
                input_ids: Any,
                scores: Any,
                **_: Any
            ) -> Any:

                # Calculate the number of newly generated tokens.
                if on_token is not None:
                    on_token(
                        int(input_ids.shape[1] - n_in)
                    )

                # Return False for every batch item:
                # do not stop generation through this hook.
                return torch.zeros(
                    input_ids.shape[0],
                    dtype=torch.bool,
                    device=input_ids.device
                )

        # Disable gradient calculation during inference.
        with torch.inference_mode():

            # Generate the response.
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=StoppingCriteriaList([_Hook()]),
                pad_token_id=self.tok.eos_token_id
            )

        # Remove the original prompt tokens and decode only new tokens.
        return str(
            self.tok.decode(
                out[0, n_in:],
                skip_special_tokens=True
            )
        )