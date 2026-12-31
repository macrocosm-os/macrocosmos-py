"""Uploading an adapter trained elsewhere, and starting a session from it."""

import hashlib
import importlib
import json

import httpx
import pytest

from macrocosmos import post_training

from .helpers import MODEL, client, write_adapter


def test_an_uploaded_adapter_starts_a_session_on_its_base_model_and_rank(
    gw, service, tmp_path
):
    weights = write_adapter(tmp_path)
    path = post_training.upload(tmp_path, MODEL, client=service)
    (up,) = gw.uploads.values()
    assert up["file"] == weights and up["finished"]
    assert up["body"]["sha256"] == hashlib.sha256(weights).hexdigest()
    assert up["body"]["header"].encode() == weights[8:-256]  # as it is in the file
    trainer = service.create_training_client_from_state(path).result()
    session = gw.sessions[trainer.session_id]
    assert session["base_model"] == MODEL
    assert session["requirements"]["max_lora_rank"] == 8
    assert [(x["path"], x["optimizer"]) for x in gw.loads] == [(path, False)]


def test_an_uploaded_adapter_loads_into_an_open_model(gw, service, tmp_path):
    write_adapter(tmp_path)
    path = post_training.upload(str(tmp_path), MODEL, client=service)
    trainer = service.create_lora_training_client(MODEL, rank=8).result()
    trainer.load_state(path).result()
    assert gw.loads[-1]["path"] == path
    other_rank = service.create_lora_training_client(MODEL, rank=16).result()
    with pytest.raises(post_training.ConflictError, match="rank"):
        other_rank.load_state(path)


def test_a_start_that_cannot_work_is_refused_before_a_session_opens(
    gw, service, tmp_path
):
    path = "mc://uploads/upl-" + "0" * 24
    with pytest.raises(ValueError, match="no optimizer state"):
        service.create_training_client_from_state_with_optimizer(path)
    with pytest.raises(post_training.NotFoundError, match="resuming from"):
        service.create_training_client_from_state(path)
    with pytest.raises(ValueError, match="not a saved state"):
        service.create_training_client_from_state("mc://uploads/../x")
    write_adapter(tmp_path)
    path = post_training.upload(tmp_path, MODEL, client=service)
    with pytest.raises(ValueError, match="not 'another/model'"):
        service.create_training_client_from_state(path, base_model="another/model")
    assert gw.sessions == {}


def test_the_base_model_is_the_configs_unless_given(gw, service, tmp_path):
    write_adapter(tmp_path)
    with pytest.raises(ValueError, match="base_model="):
        post_training.upload(tmp_path, client=service)
    write_adapter(tmp_path, base_model_name_or_path=MODEL)
    post_training.upload(tmp_path, client=service)
    (up,) = gw.uploads.values()
    assert up["body"]["base_model"] == MODEL
    with pytest.raises(post_training.UnprocessableEntityError, match="not registered"):
        post_training.upload(tmp_path, "nobody/nothing", client=service)


@pytest.mark.parametrize("puts", [[503, 502], [None], [200]])
def test_an_upload_is_retried_from_its_start_until_storage_has_it(
    gw, service, tmp_path, no_backoff, puts
):
    """None: storage took the file and the reply was lost, so the retry's 412 is good."""
    weights = write_adapter(tmp_path)
    gw.fail_puts = list(puts)
    post_training.upload(tmp_path, MODEL, client=service)
    (up,) = gw.uploads.values()
    assert up["file"] == weights
    assert len(gw.storage_requests) == (
        3 if puts == [503, 502] else len(puts) + (puts == [None])
    )


def test_storage_never_receives_the_api_key_and_a_refusal_ends_the_upload(
    gw, service, tmp_path, no_backoff
):
    write_adapter(tmp_path)
    gw.fail_puts = [403]
    with pytest.raises(post_training.PermissionDeniedError) as refused:
        post_training.upload(tmp_path, MODEL, client=service)
    assert "sig=" not in str(refused.value)  # the signed URL isn't shown
    assert [r.method for r in gw.storage_requests] == ["PUT"]
    assert "x-api-key" not in gw.storage_requests[0].headers
    assert gw.calls("POST", r".*/finish") == []


def test_only_https_storage_is_uploaded_to(gw, service, tmp_path):
    with pytest.raises(post_training.PostTrainingError, match="not an https URL"):
        service._gw.put_file("http://elsewhere.test/x?sig=1", {}, None)
    assert gw.storage_requests == []


def test_what_isnt_an_adapter_is_refused_before_anything_is_sent(gw, service, tmp_path):
    with pytest.raises(FileNotFoundError, match="no .safetensors file"):
        post_training.upload(tmp_path, MODEL, client=service)
    write_adapter(tmp_path)
    (tmp_path / "adapter_config.json").rename(tmp_path / "config.txt")
    with pytest.raises(FileNotFoundError, match="no adapter config"):
        post_training.upload(tmp_path, MODEL, client=service)
    write_adapter(tmp_path)
    for data in (
        b"",
        b"PK\x03\x04 a zip archive",
        (4).to_bytes(8, "little") + b"\xff" * 4,
    ):
        (tmp_path / "adapter_model.safetensors").write_bytes(data)
        with pytest.raises(post_training.PostTrainingError, match="safetensors"):
            post_training.upload(tmp_path, MODEL, client=service)
    (tmp_path / "adapter_config.json").write_text(json.dumps([]))
    with pytest.raises(ValueError, match="JSON object"):
        post_training.upload(tmp_path, MODEL, client=service)
    assert gw.uploads == {}


def _several(folder):
    """Two adapters in one folder, `math` and `code`, that differ in their alpha."""
    for name, alpha in (("math", 16), ("code", 64)):
        write_adapter(folder, lora_alpha=alpha)
        (folder / "adapter_config.json").rename(folder / f"{name}.json")
        (folder / "adapter_model.safetensors").rename(folder / f"{name}.safetensors")


def test_a_folder_with_one_adapter_is_uploaded_whatever_its_files_are_called(
    gw, service, tmp_path
):
    """Files that aren't an adapter's don't count, nor do macOS's `._` copies."""
    weights = write_adapter(tmp_path)
    (tmp_path / "adapter_config.json").rename(tmp_path / "math.json")
    (tmp_path / "adapter_model.safetensors").rename(tmp_path / "math.safetensors")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "README.md").write_text("notes")
    (tmp_path / "._math.safetensors").write_bytes(b"macOS")
    (tmp_path / "checkpoint-100").mkdir()
    write_adapter(tmp_path / "checkpoint-100")
    post_training.upload(tmp_path, MODEL, client=service)
    (up,) = gw.uploads.values()
    assert up["file"] == weights and up["body"]["adapter_config"]["r"] == 8


def test_a_folder_with_several_adapters_is_refused_until_the_files_are_named(
    gw, service, tmp_path
):
    _several(tmp_path)
    with pytest.raises(ValueError, match="code.safetensors, math.safetensors"):
        post_training.upload(tmp_path, MODEL, client=service)
    (tmp_path / "code.safetensors").unlink()  # one weights file, still two configs
    with pytest.raises(ValueError, match="code.json, math.json"):
        post_training.upload(tmp_path, MODEL, client=service)
    # The usual names don't make one of several the one that is meant.
    write_adapter(tmp_path)
    with pytest.raises(ValueError, match="adapter_model.safetensors, math.safetensors"):
        post_training.upload(tmp_path, MODEL, client=service)
    assert gw.uploads == {}
    post_training.upload(
        base_model=MODEL,
        weights=tmp_path / "math.safetensors",
        config=str(tmp_path / "math.json"),
        client=service,
    )
    (up,) = gw.uploads.values()
    assert up["file"] == (tmp_path / "math.safetensors").read_bytes()
    assert up["body"]["adapter_config"]["lora_alpha"] == 16


def test_a_folder_and_files_are_never_mixed(gw, service, tmp_path):
    write_adapter(tmp_path)
    weights = tmp_path / "adapter_model.safetensors"
    config = tmp_path / "adapter_config.json"
    for folder, files in (
        (tmp_path, {"weights": weights, "config": config}),
        (tmp_path, {"weights": weights}),
        (tmp_path, {"config": config}),
        (None, {"weights": weights}),
        (None, {"config": config}),
        (None, {}),
    ):
        with pytest.raises(ValueError, match="give the adapter's folder, or"):
            post_training.upload(folder, MODEL, client=service, **files)
    with pytest.raises(NotADirectoryError, match="not a folder"):
        post_training.upload(weights, MODEL, client=service)
    with pytest.raises(FileNotFoundError, match="gone.json is not a file"):
        post_training.upload(
            base_model=MODEL,
            weights=weights,
            config=tmp_path / "gone.json",
            client=service,
        )
    assert gw.uploads == {}


def test_an_upload_without_a_client_makes_its_own(gw, tmp_path, monkeypatch):
    made = []

    def make():
        made.append(client(gw))
        return made[0]

    module = importlib.import_module("macrocosmos.post_training.upload")
    monkeypatch.setattr(module, "PostTrainingClient", make)
    write_adapter(tmp_path)
    assert post_training.upload(tmp_path, MODEL).startswith("mc://uploads/upl-")
    assert made[0]._gw.closed


def test_a_file_that_changes_during_the_upload_never_passes_as_whole(
    gw, service, tmp_path, no_backoff, monkeypatch
):
    """Shorter than its signed length by the time it is sent: an error, not a save."""
    write_adapter(tmp_path)
    put = service._gw.put_file

    def shrunk(url, headers, file):
        with open(file.name, "r+b") as f:
            f.truncate(20)
        put(url, headers, file)

    monkeypatch.setattr(service._gw, "put_file", shrunk)
    with pytest.raises(
        (post_training.PostTrainingError, AssertionError, httpx.HTTPError)
    ):
        post_training.upload(tmp_path, MODEL, client=service)


@pytest.mark.parametrize("status", [404, 405])
def test_a_gateway_from_before_uploads_says_so(gw, service, tmp_path, status):
    write_adapter(tmp_path)
    gw._start_upload = lambda _body: httpx.Response(
        status, json={"detail": "Not Found"}
    )
    with pytest.raises(post_training.NotSupportedError, match="can't take uploaded"):
        post_training.upload(tmp_path, MODEL, client=service)
