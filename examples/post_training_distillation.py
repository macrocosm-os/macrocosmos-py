"""Live distillation demo: a small model learns from a bigger one on Macrocosmos GPUs.

    python examples/post_training_distillation.py
    python examples/post_training_distillation.py steps=40 teacher_model=Qwen/Qwen3.5-9B

Needs an API key: run `mc auth login` once, or set MACROCOSMOS_POST_TRAINING_API_KEY.

On-policy distillation, as in Tinker's cookbook. The student, a LoRA adapter on a
small model, answers questions. The teacher, a bigger model of the same family and
so the same tokenizer, scores every token of each answer with `compute_logprobs`.
Each token's advantage is how much more likely the teacher found it than the
student did: minus the per-token reverse KL. Training on that with
`importance_sampling` pulls the student, token by token, toward what the teacher
would have said, with no reward function. The KL falls as it does.

The task: multiply two three-digit numbers and reply with the number. On 64
held-out questions, answered greedily, the 27B teacher got 97% and the 4B student
81% before training and about 95% by step 20; `exact` (on each step's sampled
answers, so noisier) shows the student closing the gap.

The training settings are the ones that keep it stable: LoRA on attention and MLP
only (`train_unembed=False`), learning rate 4e-5, Adam's eps 1e-8 and the gradient
clipped to norm 1. With the SDK's defaults (LoRA on the unembedding too, lr 1e-4,
eps 1e-12, no clipping) each step is a full-size Adam step on a few hundred tokens
of noisy signal, and the student drifts away from the teacher instead.
"""

import dataclasses
import random
import sys
import time
from dataclasses import dataclass

import macrocosmos as mc
from macrocosmos.post_training import types


@dataclass
class Config:
    student_model: str = "Qwen/Qwen3.5-4B"
    teacher_model: str = "Qwen/Qwen3.8-27B"  # same tokenizer as the student
    lora_rank: int = 32
    steps: int = 20
    questions_per_step: int = 32
    samples_per_question: int = 4
    learning_rate: float = 4e-5
    max_tokens: int = 32
    seed: int = 0


def main(config: Config) -> None:
    rng = random.Random(config.seed)
    print(
        f"\n{BOLD}Distilling {config.teacher_model} into {config.student_model}{RESET}\n"
    )

    # 1. A client, the student's LoRA adapter and the teacher. Leaving the `with`
    #    block frees the GPUs.
    with mc.PostTrainingClient(app_name="post-training-distillation-demo") as client:
        student = client.create_lora_training_client(
            base_model=config.student_model,
            rank=config.lora_rank,
            train_unembed=False,  # LoRA on the 248k-token unembedding destabilises it
        ).result()
        teacher = client.create_sampling_client(base_model=config.teacher_model)
        say("ready:", student.model_id)
        tokenizer = student.get_tokenizer()
        end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        params = types.SamplingParams(
            max_tokens=config.max_tokens, temperature=1.0, stop=[end]
        )
        adam = types.AdamParams(
            learning_rate=config.learning_rate, eps=1e-8, grad_clip_norm=1.0
        )

        # The target: how often the teacher itself gets these right.
        target = [new_question(rng) for _ in range(16)]
        futures = [
            teacher.sample(chat_prompt(tokenizer, q), 1, params) for q, _ in target
        ]
        hits = [
            exact(tokenizer, f.result().sequences[0], a)
            for (_, a), f in zip(target, futures)
        ]
        say(f"teacher exact {sum(hits) / len(hits):.0%}")

        for step in range(config.steps):
            # 2. The student answers, as it is now.
            sampler = student.save_weights_and_get_sampling_client().result()
            questions = [new_question(rng) for _ in range(config.questions_per_step)]
            prompts = [chat_prompt(tokenizer, q) for q, _ in questions]
            futures = [
                sampler.sample(p, config.samples_per_question, params) for p in prompts
            ]
            answers = [
                (prompt, answer, seq)
                for prompt, (_, answer), f in zip(prompts, questions, futures)
                for seq in f.result().sequences
                if seq.tokens
            ]

            # 3. The teacher scores every token of every answer, all at once.
            scores = [
                teacher.compute_logprobs(prompt + list(seq.tokens))
                for prompt, _, seq in answers
            ]

            # 4. Each token's advantage: the teacher's logprob minus the student's.
            data, kls, hits = [], [], []
            for (prompt, answer, seq), score in zip(answers, scores):
                teacher_lp = score.result()[len(prompt) :]  # the answer's tokens
                kl = [s - t for s, t in zip(seq.logprobs, teacher_lp)]
                data.append(to_datum(prompt, seq, [-k for k in kl]))
                kls += kl
                hits.append(exact(tokenizer, seq, answer))

            show_step(step, kls, hits, answers[0], tokenizer)

            # 5. Train toward the teacher.
            student.forward_backward(data, loss_fn="importance_sampling")
            student.optim_step(adam).result()

        # 6. Keep the distilled adapter: `mc checkpoint download PATH` fetches it.
        saved = student.save_weights_for_sampler(name="final").result()
        say("saved:", saved.path)

    say("sessions closed, GPUs released")


# --- details: the task, the training examples, output -----------------------------------


def new_question(rng: random.Random):
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return f"What is {a} * {b}? Reply with only the number.", str(a * b)


def chat_prompt(tokenizer, question: str) -> list:
    """A Qwen3 user turn, then the assistant's turn opened (thinking off)."""
    return tokenizer.encode(
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )


def exact(tokenizer, seq, answer: str) -> bool:
    reply = tokenizer.decode(seq.tokens, skip_special_tokens=True)
    return reply.strip().replace(",", "") == answer


def to_datum(prompt: list, seq, advantages: list):
    """One answer as an `importance_sampling` example: the student's logprobs for
    its tokens, and each token's own advantage."""
    tokens = prompt + list(seq.tokens)
    pad = [0.0] * (len(prompt) - 1)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(tokens[1:], "int64"),
            "logprobs": types.TensorData(pad + list(seq.logprobs)),
            "advantages": types.TensorData(pad + advantages),
        },
    )


BOLD, DIM, GREEN, CYAN, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[36m", "\033[0m"


def say(*parts) -> None:
    print(f"{CYAN}▸{RESET} " + " ".join(str(p) for p in parts))


def show_step(step: int, kls: list, hits: list, example, tokenizer) -> None:
    kl = sum(kls) / len(kls)
    rate = sum(hits) / len(hits)
    filled = round(rate * 28)
    prompt, answer, seq = example
    reply = tokenizer.decode(seq.tokens, skip_special_tokens=True).strip()
    print(
        f"{BOLD}step {step:>2}{RESET}  {GREEN}{'█' * filled}{RESET}{DIM}{'·' * (28 - filled)}{RESET}"
        f"  exact {rate:4.0%}  kl/token {kl:.3f}   {DIM}{answer} ← {reply!r}{RESET}"
    )


def parse(argv: list) -> Config:
    """`key=value` arguments override Config's defaults."""
    defaults, names = Config(), [f.name for f in dataclasses.fields(Config)]
    overrides = {}
    for arg in argv:
        key, _, value = arg.partition("=")
        if key not in names:
            raise SystemExit(f"unknown setting {key!r}; settings: {', '.join(names)}")
        overrides[key] = type(getattr(defaults, key))(value)
    return dataclasses.replace(defaults, **overrides)


if __name__ == "__main__":
    started = time.monotonic()
    main(parse(sys.argv[1:]))
    print(f"{DIM}done in {time.monotonic() - started:.0f}s{RESET}\n")
