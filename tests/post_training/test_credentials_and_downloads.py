"""Saved keys survive concurrent changes and unreadable files; downloads never
overwrite unless asked, and write through no fixed temporary name."""

import threading

import pytest

from macrocosmos.post_training import _http, credentials
from macrocosmos.post_training.download import download_files

from .helpers import MODEL, client


@pytest.fixture(autouse=True)
def own_file(tmp_path, monkeypatch):
    monkeypatch.setenv(credentials.CREDENTIALS_FILE_ENV, str(tmp_path / "c.json"))
    return tmp_path / "c.json"


def test_concurrent_saves_all_land():
    urls = [f"https://gw{i}.test" for i in range(20)]
    threads = [
        threading.Thread(target=credentials.store_key, args=(u, f"key-{i}"))
        for i, u in enumerate(urls)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [credentials.stored_key(u) for u in urls] == [f"key-{i}" for i in range(20)]


def test_an_unreadable_file_is_never_taken_as_empty(own_file):
    own_file.write_text("{not json")
    with pytest.raises(credentials.CredentialsFileError):
        credentials.store_key("https://gw.test", "k")
    with pytest.raises(credentials.CredentialsFileError):
        credentials.forget_key("https://gw.test")
    assert own_file.read_text() == "{not json"  # untouched
    assert credentials.stored_key("https://gw.test") is None  # reading: no key


def test_replace_false_keeps_a_saved_key():
    credentials.store_key("https://gw.test", "first")
    with pytest.raises(credentials.KeyAlreadySaved):
        credentials.store_key("https://gw.test", "second", replace=False)
    assert credentials.stored_key("https://gw.test") == "first"


def test_the_gateway_root_is_a_valid_prefix(monkeypatch):
    monkeypatch.setattr(_http, "API_PREFIX", "")  # MACROCOSMOS_..._API_PREFIX=/
    _http.Gateway(api_key="k", base_url="https://gw.test").close()


@pytest.mark.parametrize("prefix", ["https://evil.test/v1", "//evil.test/v1", "v1"])
def test_the_api_prefix_must_be_a_path(monkeypatch, prefix):
    monkeypatch.setattr(_http, "API_PREFIX", prefix)
    with pytest.raises(ValueError, match="must be a path"):
        _http.Gateway(api_key="k", base_url="https://gw.test")


def test_a_download_doesnt_overwrite_unless_asked(gw, tmp_path):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        path = trainer.save_weights_for_sampler().result().path
        written = download_files(path, str(tmp_path), client=service)
        (tmp_path / "adapter_config.json").write_text("edited")
        with pytest.raises(FileExistsError):
            download_files(path, str(tmp_path), client=service, overwrite=False)
    assert (tmp_path / "adapter_config.json").read_text() == "edited"
    assert sorted(written) == sorted(p.name for p in tmp_path.iterdir())


def test_a_download_works_where_hard_links_dont(gw, tmp_path, monkeypatch):
    import os

    def no_links(src, dst):
        raise OSError(1, "Operation not permitted")  # exFAT and the like

    monkeypatch.setattr(os, "link", no_links)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        path = trainer.save_weights_for_sampler().result().path
        written = download_files(path, str(tmp_path), client=service, overwrite=False)
        assert written
        with pytest.raises(FileExistsError):
            download_files(path, str(tmp_path), client=service, overwrite=False)


def test_without_hard_links_a_file_written_meanwhile_isnt_overwritten(
    gw, tmp_path, monkeypatch
):
    import os

    real_open = os.open

    def no_links(src, dst):
        raise OSError(1, "Operation not permitted")

    def another_writer_first(path, flags, *args):
        if str(path).endswith("adapter_config.json"):  # it lands between our steps
            with open(path, "w") as f:
                f.write("theirs")
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(os, "open", another_writer_first)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        path = trainer.save_weights_for_sampler().result().path
        with pytest.raises(FileExistsError):
            download_files(path, str(tmp_path), client=service, overwrite=False)
    assert (tmp_path / "adapter_config.json").read_text() == "theirs"


def test_without_hard_links_a_failed_copy_leaves_nothing_behind(
    gw, tmp_path, monkeypatch
):
    import os
    import shutil

    real_copy = shutil.copyfileobj
    failures = [OSError(28, "No space left on device")]

    def full_drive_once(src, dst, *args):
        if failures:
            dst.write(b"par")  # part of it landed
            raise failures.pop()
        return real_copy(src, dst, *args)

    def no_links(src, dst):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(shutil, "copyfileobj", full_drive_once)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        path = trainer.save_weights_for_sampler().result().path
        with pytest.raises(OSError, match="No space"):
            download_files(path, str(tmp_path), client=service, overwrite=False)
        assert list(tmp_path.iterdir()) == []  # nothing half written, no .part
        assert download_files(path, str(tmp_path), client=service, overwrite=False)
