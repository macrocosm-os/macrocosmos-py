"""Images in prompts and training data."""

import base64
import json
import struct
from types import SimpleNamespace

import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import images, types
from macrocosmos.post_training.utils import render_prompt, score

from .helpers import MODEL

PAD = 99
SETTINGS = {
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "patch_size": 16,
    "merge_size": 2,
    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
}


def png(width, height, sizes=1):
    header = struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height)
    return b"\x89PNG\r\n\x1a\n" + (header + bytes(9)) * sizes + bytes(4) + b"IDAT"


def jpeg(width, height):
    app0 = b"\xff\xe0" + struct.pack(">H", 4) + b"JF"
    frame = b"\xff\xc0" + struct.pack(">HBHH", 7, 8, height, width)
    return b"\xff\xd8" + app0 + b"\xff" + frame + b"\xff\xda" + b"pixels"


class Tokenizer:
    unk_token_id = None

    def __init__(self, vocab):
        self.vocab = vocab

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


@pytest.fixture(autouse=True)
def hub(monkeypatch, tmp_path):
    """The Hub's image settings and tokenizer, without the network."""
    import huggingface_hub

    config = tmp_path / "preprocessor_config.json"
    config.write_text(json.dumps(SETTINGS))
    downloads = []

    def download(repo, filename, revision=None):
        downloads.append((repo, filename, revision))
        return str(config)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    images._settings.cache_clear()
    hub = SimpleNamespace(
        config=config,
        tokenizer=Tokenizer({"<|image_pad|>": PAD}),
        downloads=downloads,
    )
    for module in (tinker.sampling_client, tinker.training_client):
        monkeypatch.setattr(module, "load_tokenizer", lambda *_: hub.tokenizer)
    yield hub
    images._settings.cache_clear()


@pytest.fixture
def trainer(service):
    return service.create_lora_training_client(base_model=MODEL).result()


@pytest.fixture
def sampler(trainer):
    return trainer.save_weights_and_get_sampling_client().result()


def sent(gw, pattern):
    return json.loads(gw.calls("POST", pattern)[-1].content)


IMAGE = types.ImageChunk(data=b"file", format="png", expected_tokens=3)
PROMPT = types.ModelInput(
    [types.EncodedTextChunk([1, 2]), IMAGE, types.EncodedTextChunk([4])]
)
ON_WIRE = [
    {
        "offset": 2,
        "length": 3,
        "format": "png",
        "data": base64.b64encode(b"file").decode(),
    }
]


@pytest.mark.parametrize(
    "width, height, tokens",
    # What transformers' image processor makes of each size for Qwen3.5 to Qwen4.
    [(448, 448, 196), (1, 1, 64), (150, 1, 98), (6000, 33, 188), (3000, 5000, 14664)],
)
@pytest.mark.parametrize("file, fmt", [(png, "png"), (jpeg, "jpeg")])
def test_an_image_chunk_counts_its_tokens(trainer, file, fmt, width, height, tokens):
    chunk = trainer.image_chunk(file(width, height))
    assert (chunk.format, chunk.expected_tokens) == (fmt, tokens)


def test_an_image_chunk_from_a_path_or_a_pillow_image(sampler, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(png(448, 448))
    pillow = SimpleNamespace(save=lambda f, fmt: f.write(png(448, 448)))
    for image in (path, str(path), pillow):
        assert sampler.image_chunk(image).data == png(448, 448)


@pytest.mark.parametrize(
    "file, why",
    [
        (b"GIF89a", "PNG or JPEG"),
        (png(8, 8)[:18], "not a readable png"),
        (png(8, 8, sizes=2), "not a readable png"),
        (png(0, 8), "not a readable png"),
        (jpeg(8, 8)[:12], "not a readable jpeg"),
        (png(8000, 8), "long and thin"),
    ],
)
def test_a_file_that_is_no_image_is_refused(trainer, file, why):
    with pytest.raises(ValueError, match=why):
        trainer.image_chunk(file)


def test_an_image_processor_it_does_not_know_is_not_guessed_at(trainer, hub):
    hub.config.write_text(json.dumps({**SETTINGS, "image_processor_type": "Other"}))
    with pytest.raises(tinker.NotSupportedError, match="expected_tokens"):
        trainer.image_chunk(png(8, 8))


def test_a_prompt_with_an_image_is_sampled(gw, sampler):
    response = sampler.sample(PROMPT, num_samples=2).result()
    assert len(response.sequences) == 2
    [prompt] = sent(gw, "/v1/sampling")["prompts"]
    assert prompt["prompt_tokens"] == [1, 2, PAD, PAD, PAD, 4]
    assert prompt["images"] == ON_WIRE


def test_a_datum_with_an_image_is_trained(gw, trainer):
    inputs = {"target_tokens": [0] * 5 + [7], "weights": [0.0] * 5 + [1.0]}
    text = types.Datum(types.ModelInput.from_ints([5]), {"target_tokens": [6]})
    trainer.forward_backward(
        [types.Datum(PROMPT, inputs), text], "cross_entropy"
    ).result()
    with_image, without = sent(gw, "/v1/models/.*/forward_backward")["data"]
    assert with_image["tokens"] == [1, 2, PAD, PAD, PAD, 4]
    assert with_image["images"] == ON_WIRE
    assert "images" not in without


def test_a_datum_already_in_wire_form_keeps_its_images():
    datum = {"tokens": [PAD] * 3, "inputs": {"target_tokens": [0] * 3}}
    image = {**ON_WIRE[0], "offset": 0}
    assert types.datum_to_wire({**datum, "images": [image]})["images"] == [image]


def test_tinkers_own_image_chunks_are_taken(gw, sampler):
    chunk = SimpleNamespace(type="image", data=b"file", format="png", expected_tokens=3)
    text = SimpleNamespace(type="encoded_text", tokens=[1, 2])
    sampler.sample(SimpleNamespace(chunks=[text, chunk])).result()
    assert sent(gw, "/v1/sampling")["prompts"][0]["images"] == ON_WIRE


def test_an_image_without_its_token_count_is_refused_before_sending(gw, sampler):
    prompt = types.ModelInput([types.ImageChunk(data=b"file", format="png")])
    with pytest.raises(ValueError, match="expected_tokens"):
        sampler.sample(prompt)
    with pytest.raises(ValueError, match="expected_tokens"):
        prompt.length
    assert not gw.calls("POST", "/v1/sampling")


def test_a_model_without_an_image_token_is_refused(sampler, hub):
    hub.tokenizer = Tokenizer({})
    with pytest.raises(tinker.NotSupportedError, match="doesn't take images"):
        sampler.sample(PROMPT)


def test_an_older_gateway_is_named_as_the_reason(gw, trainer, sampler):
    gw.takes_images = False
    with pytest.raises(tinker.NotSupportedError, match="newer gateway"):
        sampler.sample(PROMPT).result()
    datum = types.Datum(PROMPT, {"target_tokens": [0] * 6})
    with pytest.raises(tinker.NotSupportedError, match="newer gateway"):
        trainer.forward_backward([datum], "cross_entropy").result()


def test_prompt_logprobs_are_refused_for_images(sampler):
    with pytest.raises(tinker.NotSupportedError, match="prompt with images"):
        sampler.compute_logprobs(PROMPT, 2)
    with pytest.raises(tinker.NotSupportedError, match="prompt with images"):
        sampler.sample(PROMPT, include_prompt_logprobs=True)


def test_to_ints_is_for_text_only():
    with pytest.raises(ValueError, match="has an image"):
        PROMPT.to_ints()


def test_render_prompt_puts_images_before_the_text(hub):
    prompt = render_prompt(hub.tokenizer, "Hi", images=[IMAGE, IMAGE])
    parts = [
        "<image>"
        if isinstance(c, types.ImageChunk)
        else "".join(chr(t) for t in c.tokens)
        for c in prompt.chunks
    ]
    assert "".join(parts) == (
        "<|im_start|>user\n<|vision_start|><image><|vision_end|>"
        "<|vision_start|><image><|vision_end|>Hi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_score_keeps_the_prompts_image(gw, trainer, sampler):
    result = sampler.sample(PROMPT, num_samples=2).result()
    data, _ = score(PROMPT, result, reward=lambda tokens: float(len(tokens)))
    trainer.forward_backward(data, "importance_sampling").result()
    for datum, seq in zip(data, result.sequences):
        assert datum.model_input.length == PROMPT.length + len(seq.tokens) - 1
        targets = datum.loss_fn_inputs["target_tokens"].tolist()
        assert targets == [2, 0, 0, 0, 4, *seq.tokens]
    body = sent(gw, "/v1/models/.*/forward_backward")
    assert [d["images"] for d in body["data"]] == [ON_WIRE] * 2


def test_image_settings_are_the_base_models_wherever_its_tokenizer_is(gw, service, hub):
    """The trainer and samplers count an image with the base model's own processor,
    so a tokenizer kept in another repo doesn't move where the settings come from."""
    gw.tokenizers[MODEL] = ("org/tokenizer-only", "abc123")
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.image_chunk(png(448, 448))
    sampler = service.create_sampling_client(base_model=MODEL)
    sampler.image_chunk(png(448, 448))
    assert set(hub.downloads) == {(MODEL, "preprocessor_config.json", None)}


def test_older_configs_give_the_pixel_limits_at_the_top(trainer, hub):
    old = {k: v for k, v in SETTINGS.items() if k != "size"}
    old.update(min_pixels=65536, max_pixels=16777216)
    hub.config.write_text(json.dumps(old))
    assert trainer.image_chunk(png(448, 448)).expected_tokens == 196


def test_top_level_pixel_limits_win_over_size_as_in_transformers(trainer, hub):
    """transformers' Qwen2-VL processor lets `min_pixels`/`max_pixels` override `size`."""
    hub.config.write_text(json.dumps({**SETTINGS, "max_pixels": 50176}))
    # 448x448 is 200704 pixels: shrunk by 2 to fit 50176, 7x7 squares of 32.
    assert trainer.image_chunk(png(448, 448)).expected_tokens == 49


def test_what_a_config_leaves_out_is_the_processors_default(trainer, hub):
    hub.config.write_text(json.dumps({"image_processor_type": "Qwen2VLImageProcessor"}))
    # Patch 14 and merge 2: 448 / 28 = 16 squares a side.
    assert trainer.image_chunk(png(448, 448)).expected_tokens == 256


@pytest.mark.parametrize(
    "bad",
    [{"size": "big"}, {"patch_size": 0}, {"merge_size": "2"}, {"max_pixels": -1}],
)
def test_unreadable_image_settings_are_not_supported(trainer, hub, bad):
    hub.config.write_text(json.dumps({**SETTINGS, **bad}))
    with pytest.raises(tinker.NotSupportedError, match="image settings can't be read"):
        trainer.image_chunk(png(448, 448))


def test_a_pillow_image_png_holds_is_sent_as_it_is(sampler):
    """16-bit stays 16-bit: no conversion unless PNG can't hold the mode."""
    converted = []

    class Pillow:
        mode = "I;16"

        def convert(self, mode):
            converted.append(mode)
            return self

        def save(self, buffer, fmt):
            buffer.write(png(448, 448))

    sampler.image_chunk(Pillow())
    assert converted == []


def test_a_pillow_image_png_cannot_hold_is_sent_as_rgb(sampler):
    class Pillow:  # Pillow's Image, as far as image_chunk uses it
        def __init__(self, mode):
            self.mode = mode

        def convert(self, mode):
            return Pillow(mode)

        def save(self, buffer, fmt):
            if self.mode == "CMYK":
                raise OSError("cannot write mode CMYK as PNG")
            buffer.write(png(448, 448))

    chunk = sampler.image_chunk(Pillow("CMYK"))
    assert chunk.format == "png" and chunk.expected_tokens == 196


@pytest.mark.parametrize(
    "mode, chain",
    [
        ("RGBa", ["RGBA"]),
        ("PA", ["RGBA"]),
        ("La", ["LA"]),
        ("I;16L", ["I", "I;16"]),
        ("CMYK", ["RGB"]),
    ],
)
def test_a_mode_png_cannot_hold_goes_to_the_nearest_one_it_can(sampler, mode, chain):
    """Transparency and 16-bit depth survive; only what has no PNG kin goes to RGB."""
    converted = []

    class Pillow:
        def __init__(self, mode):
            self.mode = mode

        def convert(self, to):
            converted.append(to)
            return Pillow(to)

        def save(self, buffer, fmt):
            if self.mode == mode:
                raise OSError(f"cannot write mode {mode} as PNG")
            buffer.write(png(448, 448))

    sampler.image_chunk(Pillow(mode))
    assert converted == chain
