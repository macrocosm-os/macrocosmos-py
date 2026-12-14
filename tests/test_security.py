"""Regression tests for the security review's findings (LoggerClient files and
signals, plaintext settings, downloads, tokenizer loading, CLI output)."""

import logging
import os
import signal
import stat
import sys
import tempfile
import threading

import httpx
import pytest

from macrocosmos.post_training import _http
from macrocosmos.post_training.errors import PostTrainingError

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")


# --- LoggerClient: its run files ---------------------------------------------------


@posix_only
def test_runs_live_in_a_private_directory(tmp_path):
    from macrocosmos.resources.logging.file_manager import private_run_root

    root = private_run_root(tmp_path)
    assert root.parent == tmp_path and str(os.getuid()) in root.name
    assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700
    assert private_run_root(tmp_path) == root  # the same one next time


@posix_only
def test_a_planted_symlink_is_never_used_as_the_private_directory(tmp_path):
    from macrocosmos.resources.logging.file_manager import private_run_root

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / f"macrocosmos-logger-{os.getuid()}").symlink_to(elsewhere)
    root = private_run_root(tmp_path)
    assert root.resolve() != elsewhere.resolve()
    assert not root.is_symlink() and stat.S_IMODE(os.lstat(root).st_mode) == 0o700


@posix_only
def test_log_files_are_private_and_never_written_through_a_symlink(tmp_path):
    from macrocosmos.resources.logging.file_manager import File, FileType

    log = File(tmp_path / "logs.jsonl", FileType.LOG)
    log.write("line\n")
    assert stat.S_IMODE(os.lstat(tmp_path / "logs.jsonl").st_mode) == 0o600

    target = tmp_path / "victim"
    target.write_text("")
    (tmp_path / "history.jsonl").symlink_to(target)
    with pytest.raises(OSError):
        File(tmp_path / "history.jsonl", FileType.HISTORY).write("x\n")
    assert target.read_text() == ""


@posix_only
def test_a_run_directory_someone_else_can_write_is_never_written_into(tmp_path):
    from macrocosmos.resources.logging.file_manager import File, FileType

    root = tmp_path / "root"
    run = root / "mcl_run_x"
    run.mkdir(parents=True, mode=0o700)
    os.chmod(root, 0o700)
    File(run / "logs.jsonl", FileType.LOG).write("ok\n")
    os.chmod(run, 0o777)  # as if recreated by someone else, open to all
    with pytest.raises(PermissionError, match="private directory"):
        File(run / "logs.jsonl", FileType.LOG).write("secret\n")
    assert (run / "logs.jsonl").read_text() == "ok\n"


@posix_only
def test_pipes_and_symlinks_count_as_absent(tmp_path):
    from macrocosmos.resources.logging.file_manager import File, FileType

    os.mkfifo(tmp_path / "logs.jsonl")
    (tmp_path / "history.jsonl").symlink_to("/dev/zero")
    assert not File(tmp_path / "logs.jsonl", FileType.LOG).exists()
    assert not File(tmp_path / "history.jsonl", FileType.HISTORY).exists()


@pytest.fixture
def logger_in(tmp_path, monkeypatch):
    """An AsyncLogger whose temp directory is `tmp_path`; its handlers undone after."""
    from macrocosmos.resources.logger import AsyncLogger

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    made = []

    def make():
        made.append(AsyncLogger(client=object()))
        return made[-1]

    yield make
    for s, handler in before.items():
        signal.signal(s, handler)
    for logger in made:
        logger._recovery_future.result(timeout=5)


@posix_only
def test_recovery_ignores_other_peoples_and_planted_runs(logger_in, tmp_path):
    # A run left in the shared temp directory by an older version: a symlink
    # (planted) is skipped; the logger's own runs are in its private directory.
    elsewhere = tmp_path / "planted"
    elsewhere.mkdir()
    (tmp_path / "mcl_run_planted").symlink_to(elsewhere)
    logger = logger_in()
    logger._recovery_future.result(timeout=5)
    assert logger._recovery_upload_futures == []
    assert logger._temp_dir != tmp_path


def test_run_ids_are_unpredictable(logger_in):
    logger = logger_in()
    ids = {logger._generate_run_id() for _ in range(50)}
    assert len(ids) > 1


def test_ctrl_c_still_raises_keyboard_interrupt(logger_in):
    logger_in()
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)


def test_the_previous_sigterm_handler_still_runs(logger_in):
    called = []
    signal.signal(signal.SIGTERM, lambda signum, frame: called.append(signum))
    logger_in()
    signal.raise_signal(signal.SIGTERM)
    assert called == [signal.SIGTERM]


def test_a_logger_made_off_the_main_thread_leaves_signals_alone(logger_in):
    before = signal.getsignal(signal.SIGINT)
    errors = []

    def make():
        try:
            logger_in()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=make)
    t.start()
    t.join()
    assert errors == [] and signal.getsignal(signal.SIGINT) is before


# --- plaintext ---------------------------------------------------------------------


@pytest.mark.parametrize("value", ["ture", "https", "enabled"])
def test_an_unrecognised_use_https_value_is_an_error(monkeypatch, value):
    from macrocosmos.gravity_client import GravityClient

    monkeypatch.setenv("MACROCOSMOS_USE_HTTPS", value)
    with pytest.raises(ValueError, match="MACROCOSMOS_USE_HTTPS"):
        GravityClient(api_key="k", base_url="example.com:443")


@pytest.mark.parametrize("value", ["false", "0", "off"])
def test_an_explicit_no_still_turns_https_off(monkeypatch, value):
    from macrocosmos.gravity_client import GravityClient

    monkeypatch.setenv("MACROCOSMOS_USE_HTTPS", value)
    assert GravityClient(api_key="k", base_url="localhost:50051").secure is False


def test_a_plain_http_gateway_is_warned_about_unless_it_is_local(caplog):
    _http._warned_plaintext.clear()
    with caplog.at_level(logging.WARNING, logger=_http.__name__):
        for url in (
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "https://gw.example",
        ):
            _http.Gateway("k", url).close()
        assert not [r for r in caplog.records if "unencrypted" in r.getMessage()]
        _http.Gateway("k", "http://gw.example").close()
    assert [r for r in caplog.records if "unencrypted" in r.getMessage()]


# --- downloads ---------------------------------------------------------------------


def storage(routes):
    """A gateway on https whose storage answers from `routes` (url -> response)."""

    def handle(request):
        return routes[str(request.url)](request)

    return _http.Gateway(
        "k", "https://gw.example", transport=httpx.MockTransport(handle)
    )


def test_storage_downloads_are_https_only():
    gw = storage({})
    with pytest.raises(PostTrainingError, match="not an https URL"):
        gw.fetch("http://storage.example/a?sig=1")


def test_a_redirect_to_plain_http_is_refused():
    gw = storage(
        {
            "https://storage.example/a": lambda r: httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest"}
            )
        }
    )
    with pytest.raises(PostTrainingError, match="not an https URL"):
        gw.fetch("https://storage.example/a")


def test_a_redirect_to_https_is_followed():
    gw = storage(
        {
            "https://storage.example/a": lambda r: httpx.Response(
                302, headers={"location": "https://cdn.example/b"}
            ),
            "https://cdn.example/b": lambda r: httpx.Response(200, content=b"data"),
        }
    )
    assert gw.fetch("https://storage.example/a") == b"data"


def test_a_download_over_its_limit_is_refused():
    gw = storage(
        {"https://storage.example/a": lambda r: httpx.Response(200, content=b"x" * 100)}
    )
    with pytest.raises(PostTrainingError, match="more than 10 bytes"):
        gw.fetch("https://storage.example/a", limit=10)


def test_a_plain_http_gateway_may_use_http_only_on_its_own_host_or_loopback():
    routes = {
        "http://gw.example/files/a": lambda r: httpx.Response(200, content=b"own"),
        "http://127.0.0.1:9000/a": lambda r: httpx.Response(200, content=b"local"),
        "http://gw.example/files/b": lambda r: httpx.Response(
            302, headers={"location": "http://169.254.169.254/latest"}
        ),
    }
    gw = _http.Gateway(
        "k",
        "http://gw.example",
        transport=httpx.MockTransport(lambda req: routes[str(req.url)](req)),
    )
    assert gw.fetch("http://gw.example/files/a") == b"own"
    assert gw.fetch("http://127.0.0.1:9000/a") == b"local"
    with pytest.raises(PostTrainingError, match="not an https URL"):
        gw.fetch("http://storage.elsewhere/a")
    with pytest.raises(PostTrainingError, match="not an https URL"):
        gw.fetch("http://gw.example/files/b")


def test_fetch_into_streams_and_starts_again_on_a_retry(monkeypatch):
    import io

    monkeypatch.setattr(_http, "_backoff", lambda attempt: 0)
    tries = []

    def answer(request):
        tries.append(1)
        if len(tries) == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=b"abc")

    gw = storage({"https://storage.example/a": answer})
    out = io.BytesIO(b"left over from before")
    digest = gw.fetch_into("https://storage.example/a", out)
    assert out.getvalue() == b"abc"
    import hashlib

    assert digest == hashlib.sha256(b"abc").hexdigest()


def test_an_unknown_file_is_skipped_with_a_warning(tmp_path, caplog):
    import hashlib
    import importlib

    from macrocosmos.post_training.types import ExternalWeightsUrlsResponse

    download = importlib.import_module("macrocosmos.post_training.download")
    files = {
        "adapter_config.json": b"{}",
        "adapter_model.safetensors": b"weights",
        "README.md": b"new in a later gateway",
    }
    gw = storage(
        {
            f"https://storage.example/{n}": (
                lambda d: lambda r: httpx.Response(200, content=d)
            )(d)
            for n, d in files.items()
        }
    )

    class Rest:
        def get_external_weights_urls(self, path):
            class Done:
                def result(self):
                    return ExternalWeightsUrlsResponse(
                        urls={n: f"https://storage.example/{n}" for n in files},
                        sha256={
                            n: hashlib.sha256(d).hexdigest() for n, d in files.items()
                        },
                    )

            return Done()

    class Client:
        _gw = gw

        def create_rest_client(self):
            return Rest()

    with caplog.at_level(logging.WARNING):
        sizes = download.download_files(
            "mc://x/adapters/rollout-1", str(tmp_path), client=Client()
        )
    assert sizes == {"adapter_config.json": 2, "adapter_model.safetensors": 7}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(sizes)
    assert "README.md" in caplog.text


@pytest.mark.parametrize("name", ["evil.pth", "conftest.py", "adapter_model.bin"])
def test_only_the_adapters_own_files_are_ever_written(name, tmp_path, monkeypatch):
    import importlib

    from macrocosmos.post_training.types import ExternalWeightsUrlsResponse

    download = importlib.import_module("macrocosmos.post_training.download")

    class Rest:
        def get_external_weights_urls(self, path):
            class Done:
                def result(self):
                    return ExternalWeightsUrlsResponse(
                        urls={name: "https://storage.example/f"}, sha256={name: "0"}
                    )

            return Done()

    class Client:
        _gw = None

        def create_rest_client(self):
            return Rest()

    with pytest.raises(PostTrainingError, match="no download URL"):
        download.download_files(
            "mc://x/adapters/rollout-1", str(tmp_path), client=Client()
        )
    assert list(tmp_path.iterdir()) == []


# --- CLI output --------------------------------------------------------------------


def test_the_cli_error_line_escapes_control_characters(capsys):
    from macrocosmos.cli.output import Output

    Output(as_json=False).error(RuntimeError("not found \x1b]0;pwned\x07"))
    err = capsys.readouterr().err
    assert "\x1b]0" not in err and "\\x1b" in err
