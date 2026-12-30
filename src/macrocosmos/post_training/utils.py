"""Small helpers for a first RL loop: build prompts, score samples, make training data."""

from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

from .types import (
    Datum,
    EncodedTextChunk,
    ImageChunk,
    ModelInput,
    SampleResponse,
    TensorData,
    to_wire,
)

Reward = Callable[[List[int]], float]


def render_prompt(
    tokenizer: Any, text: str, images: Sequence[ImageChunk] = ()
) -> ModelInput:
    """One Qwen3 user turn with thinking off, ready to sample from: `images` (from a
    client's `image_chunk()`), then `text`."""

    def encode(part: str) -> EncodedTextChunk:
        return EncodedTextChunk(tokenizer.encode(part, add_special_tokens=False))

    chunks: List[Any] = []
    before = "<|im_start|>user\n"
    for image in images:
        chunks += [encode(f"{before}<|vision_start|>"), image]
        before = "<|vision_end|>"
    turn = f"{before}{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return ModelInput([*chunks, encode(turn)])


def contains(answer: str, tokenizer: Any) -> Reward:
    """A reward: 1.0 when the decoded completion contains `answer`, else 0.0."""
    return lambda tokens: 1.0 if answer in tokenizer.decode(tokens) else 0.0


def score(
    prompt: ModelInput, result: SampleResponse, reward: Reward
) -> Tuple[List[Datum], List[float]]:
    """Reward each completion of one prompt and turn it into an `importance_sampling` datum.

    A completion's advantage is its reward minus the group's mean reward (GRPO).
    Returns the data and the rewards, in the completions' order.
    """
    # An image's positions are never trained, so any target does there: 0.
    prompt_tokens, _ = to_wire(prompt, lambda: 0)
    rewards = [reward(seq.tokens) for seq in result.sequences]
    baseline = mean(rewards)
    n_prompt = len(prompt_tokens) - 1  # targets are next tokens, so one position fewer
    data = []
    for seq, r in zip(result.sequences, rewards):
        if seq.logprobs is None or len(seq.logprobs) != len(seq.tokens):
            raise ValueError(
                "score() needs each sequence's logprobs, one per token; "
                "this sample came back without them"
            )
        tokens = prompt_tokens + seq.tokens
        read = EncodedTextChunk(seq.tokens[:-1])  # the last token is only a target
        data.append(
            Datum(
                model_input=ModelInput([*prompt.chunks, read]),
                loss_fn_inputs={
                    "target_tokens": TensorData(tokens[1:], "int64"),
                    "logprobs": TensorData([0.0] * n_prompt + list(seq.logprobs)),
                    "advantages": TensorData(
                        [0.0] * n_prompt + [r - baseline] * len(seq.tokens)
                    ),
                },
            )
        )
    return data, rewards


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
