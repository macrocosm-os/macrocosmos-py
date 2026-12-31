"""The `macrocosmos` command, run in-process against the fake gateway."""

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import httpx
import pytest

from macrocosmos.cli import context
from macrocosmos.cli.main import main
from macrocosmos.post_training import PostTrainingClient, credentials

from .post_training.fake_gateway import FakeGateway
from .post_training.helpers import MODEL, client, write_adapter

GW = "http://gw.test"
KEY_ENV = "MACROCOSMOS_POST_TRAINING_API_KEY"


@pytest.fixture
def gw(monkeypatch):
    gw = FakeGateway()
    monkeypatch.setattr(
        context,
        "make_client",
        lambda base_url=None, api_key=None: PostTrainingClient(
            api_key=api_key, base_url=base_url, transport=gw.transport
        ),
    )
    monkeypatch.delenv(KEY_ENV, raising=False)
    return gw


@pytest.fixture
def logged_in(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "test-key")


def cli(capsys, *argv, stdin=None, monkeypatch=None):
    if stdin is not None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    code = main(["--base-url", GW, *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def as_json(text):
    return json.loads(text)


@pytest.fixture
def trained(gw):
    """A closed training run with two saved adapters, and an open one."""
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        paths = [trainer.save_weights_for_sampler().result().path for _ in range(2)]
    service = client(gw)
    open_trainer = service.create_lora_training_client(MODEL).result()
    yield trainer, paths, open_trainer
    service.close()


# --- version and usage ---------------------------------------------------------------


def test_version_in_both_formats(capsys, gw):
    from macrocosmos import __version__

    code, out, _ = cli(capsys, "version")
    assert code == 0 and out.strip() == f"mc (macrocosmos) {__version__}"
    code, out, _ = cli(capsys, "version", "--json")
    assert as_json(out) == {"version": __version__}
    code, out, _ = cli(capsys, "--json", "version")  # before or after the command
    assert as_json(out) == {"version": __version__}


def test_bad_usage_exits_2(capsys, gw):
    with pytest.raises(SystemExit) as e:
        main(["run", "list", "--limit", "0"])
    assert e.value.code == 2


def test_help_loads_neither_the_sdk_nor_transformers():
    code = (
        "import sys; from macrocosmos.cli.main import build_parser; build_parser();"
        "print('macrocosmos.post_training' in sys.modules, 'transformers' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False False"


def test_python_dash_m_runs_the_cli():
    out = subprocess.run(
        [sys.executable, "-m", "macrocosmos", "--help"], capture_output=True, text=True
    )
    assert out.returncode == 0 and "auth" in out.stdout


# --- auth ------------------------------------------------------------------------------


def test_login_checks_the_key_and_saves_it_for_this_gateway(capsys, gw, monkeypatch):
    code, out, _ = cli(
        capsys, "auth", "login", stdin="test-key\n", monkeypatch=monkeypatch
    )
    assert code == 0 and "Logged in" in out
    assert credentials.stored_key(GW) == "test-key"
    assert credentials.stored_key("https://another.gateway") is None
    path = credentials.credentials_path()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert "test-key" not in out  # never printed

    code, out, _ = cli(capsys, "auth", "status", "--json")
    status = as_json(out)
    assert code == 0 and status["source"] == "file" and status["valid"] is True
    assert status["key"] != "test-key"


def test_a_refused_key_is_an_auth_error_and_is_not_saved(capsys, gw, monkeypatch):
    code, _, err = cli(
        capsys, "auth", "login", stdin="wrong-key\n", monkeypatch=monkeypatch
    )
    assert code == 3 and "401" in err
    assert not credentials.credentials_path().exists()


def test_login_takes_the_key_as_an_argument(capsys, gw, monkeypatch):
    # For scripts and agents: `mc auth login KEY [--base-url URL]`.
    code, out, _ = cli(capsys, "auth", "login", "test-key", "--base-url", GW)
    assert code == 0 and "Logged in" in out and "test-key" not in out
    assert credentials.stored_key(GW) == "test-key"
    code, _, err = cli(capsys, "auth", "login", "wrong-key", "--force")
    assert code == 3 and credentials.stored_key(GW) == "test-key"  # refused: kept


def test_help_has_no_bare_command_line(capsys):
    for argv in (["--help"], ["auth", "--help"]):
        with pytest.raises(SystemExit):
            main(argv)
        lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
        assert "commands:" in lines and "COMMAND" not in lines
        assert any(line.startswith(("auth ", "login ")) for line in lines)


def test_login_wont_replace_a_saved_key_without_force(capsys, gw, monkeypatch):
    credentials.store_key(GW, "test-key")
    code, _, err = cli(
        capsys, "auth", "login", stdin="test-key\n", monkeypatch=monkeypatch
    )
    assert code == 1 and "--force" in err
    code, _, _ = cli(
        capsys, "auth", "login", "--force", stdin="test-key\n", monkeypatch=monkeypatch
    )
    assert code == 0


def test_the_sdk_uses_the_saved_key_and_the_environment_comes_first(gw, monkeypatch):
    credentials.store_key(GW, "test-key")
    with PostTrainingClient(base_url=GW, transport=gw.transport) as service:
        assert service._gw.key_source == "file"
        service.create_lora_training_client(MODEL).result()  # authenticated
    monkeypatch.setenv(KEY_ENV, "from-env")
    with PostTrainingClient(base_url=GW, transport=gw.transport) as service:
        assert service._gw.key_source == "environment"


def test_logout_removes_the_key_and_status_says_so(capsys, gw):
    credentials.store_key(GW, "test-key")
    code, out, _ = cli(capsys, "auth", "logout")
    assert code == 0 and "Removed" in out and credentials.stored_key(GW) is None
    code, out, err = cli(capsys, "auth", "status")
    assert code == 3 and "not logged in" in err
    code, out, _ = cli(capsys, "auth", "logout", "--json")
    assert as_json(out)["removed"] is False


def test_no_key_is_an_auth_error_that_says_how_to_log_in(capsys, gw):
    code, out, err = cli(capsys, "run", "list")
    assert code == 3 and out == ""
    assert "mc auth login" in err


def test_errors_are_json_on_stderr_with_json(capsys, gw):
    code, out, err = cli(capsys, "run", "list", "--json")
    assert code == 3 and out == ""
    assert as_json(err)["error"]["status"] == 401


# --- sessions and runs --------------------------------------------------------------------


def test_session_and_run_lists_filter_by_state(capsys, gw, logged_in, trained):
    trainer, _, open_trainer = trained
    code, out, _ = cli(capsys, "session", "list", "--json")
    sessions = as_json(out)["sessions"]
    assert code == 0 and len(sessions) == 2
    assert sessions[0]["session_id"] == open_trainer.session_id  # newest first

    code, out, _ = cli(capsys, "run", "list", "--state", "closed", "--json")
    [run] = as_json(out)["runs"]
    assert run["training_run_id"] == trainer.model_id and run["state"] == "closed"

    code, out, _ = cli(capsys, "run", "list")
    assert code == 0 and trainer.model_id in out and open_trainer.model_id in out
    assert out.splitlines()[0] == "2 training runs"
    assert out.splitlines()[1].startswith("TRAINING RUN")


def test_session_and_run_info(capsys, gw, logged_in, trained):
    trainer, paths, _ = trained
    code, out, _ = cli(capsys, "session", "info", trainer.session_id, "--json")
    assert code == 0 and as_json(out)["training_run_id"] == trainer.model_id

    for run_id in (trainer.model_id, trainer.session_id):  # a run id, or its session's
        code, out, _ = cli(capsys, "run", "info", run_id, "--json")
        run = as_json(out)
        assert code == 0 and run["training_run_id"] == trainer.model_id
        assert run["last_sampler_checkpoint"]["tinker_path"] == paths[-1]


def test_an_unknown_session_is_an_error(capsys, gw, logged_in):
    code, out, err = cli(capsys, "session", "info", "pts-nope")
    assert code == 1 and out == "" and err.startswith("Error:")


# --- checkpoints ------------------------------------------------------------------------------


def test_checkpoint_list_for_one_run_and_for_all(capsys, gw, logged_in, trained):
    trainer, paths, _ = trained
    newest_first = paths[::-1]
    code, out, _ = cli(
        capsys, "checkpoint", "list", "--run", trainer.model_id, "--json"
    )
    listed = as_json(out)
    assert code == 0 and listed["total"] == 2
    assert [c["tinker_path"] for c in listed["checkpoints"]] == newest_first
    code, out, _ = cli(capsys, "checkpoint", "list", "--json")  # every run's
    assert [c["tinker_path"] for c in as_json(out)["checkpoints"]] == newest_first
    code, out, err = cli(capsys, "checkpoint", "list", "--limit", "1", "--json")
    assert [c["tinker_path"] for c in as_json(out)["checkpoints"]] == paths[-1:]
    assert "newest 1 of 2" in err  # a note on stderr: the JSON stays clean
    code, out, _ = cli(capsys, "checkpoint", "list", "--run", trainer.session_id)
    assert code == 0 and paths[0] in out


def test_checkpoint_info(capsys, gw, logged_in, trained):
    _, paths, _ = trained
    code, out, _ = cli(capsys, "checkpoint", "info", paths[0], "--json")
    assert code == 0 and as_json(out)["tinker_path"] == paths[0]
    code, _, err = cli(capsys, "checkpoint", "info", paths[0] + "9")
    assert code == 1 and "checkpoint list" in err


def test_checkpoint_download_checks_and_writes_the_files(
    capsys, gw, logged_in, trained, tmp_path
):
    _, paths, _ = trained
    target = tmp_path / "adapter"
    code, out, err = cli(
        capsys, "checkpoint", "download", paths[0], "-o", str(target), "--json"
    )
    result = as_json(out)
    assert code == 0 and "Downloading" in err
    names = {f["name"] for f in result["files"]}
    assert (
        names == {p.name for p in target.iterdir()} and "adapter_config.json" in names
    )

    code, _, err = cli(capsys, "checkpoint", "download", paths[0], "-o", str(target))
    assert code == 1 and "--force" in err  # won't write into a directory with files
    code, out, _ = cli(
        capsys, "checkpoint", "download", paths[0], "-o", str(target), "--force"
    )
    assert code == 0 and "sha256 checked" in out


def test_checkpoint_upload_prints_the_path_to_start_from(
    capsys, gw, logged_in, tmp_path
):
    write_adapter(tmp_path)
    code, _, err = cli(capsys, "checkpoint", "upload", str(tmp_path))
    assert code == 1 and "--base-model" in err  # its config names none, as Tinker's
    code, out, err = cli(
        capsys, "checkpoint", "upload", str(tmp_path), "--base-model", MODEL, "--json"
    )
    path = as_json(out)["path"]
    assert code == 0 and "Uploading" in err
    with client(gw) as service:
        assert service.create_training_client_from_state(path).result().session_id
    code, out, _ = cli(
        capsys, "checkpoint", "upload", str(tmp_path), "--base-model", MODEL
    )
    assert code == 0 and "mc://uploads/upl-" in out and "7 days" in out


def test_checkpoint_upload_takes_a_folder_or_its_two_files_never_a_mix(
    capsys, gw, logged_in, tmp_path
):
    write_adapter(tmp_path)
    weights, config = tmp_path / "math.safetensors", tmp_path / "math.json"
    (tmp_path / "adapter_model.safetensors").rename(weights)
    (tmp_path / "adapter_config.json").rename(config)
    write_adapter(tmp_path)  # a second adapter in the folder
    upload = ("checkpoint", "upload", "--base-model", MODEL)
    files = ("--weights", str(weights), "--config", str(config))
    for argv in ((), files[:2], files[2:], (str(tmp_path), *files)):
        code, _, err = cli(capsys, *upload, *argv)
        assert code == 2 and "not a mix" in err
    code, _, err = cli(capsys, *upload, str(tmp_path))
    assert code == 1 and "math.safetensors" in err and "--weights" in err
    assert gw.uploads == {}
    code, out, err = cli(capsys, *upload, *files, "--json")
    assert code == 0 and as_json(out)["path"].startswith("mc://uploads/upl-")
    assert str(weights) in err and str(config) in err  # says which files it sends


def test_states_are_listed_by_type_and_never_downloaded(
    capsys, gw, logged_in, tmp_path
):
    """A gateway that lists saved states: the table tells them from
    adapters, a state never expires, and its download is refused before any call."""
    gw.lists_states = True
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        adapter = trainer.save_weights_for_sampler().result().path
        state = trainer.save_state("before-rl").result().path
    latest = f"mc://{trainer.model_id}/latest"

    code, out, _ = cli(capsys, "checkpoint", "list", "--run", trainer.model_id)
    assert code == 0 and out.splitlines()[1].split()[:2] == ["PATH", "TYPE"]
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines()[2:]}
    assert set(rows) == {adapter, state, latest}
    assert rows[adapter][0] == "sampler" and rows[adapter][-1] != "never"
    assert rows[state][0] == "training" and rows[state][-1] == "never"
    code, out, _ = cli(capsys, "checkpoint", "info", state)
    assert code == 0 and "never" in out

    target = tmp_path / "state"
    code, _, err = cli(capsys, "checkpoint", "download", latest, "-o", str(target))
    assert code == 1 and "load_state" in err
    assert not target.exists()
    assert gw.calls("GET", r".*/download_urls") == []


def test_run_info_shows_the_newest_state_and_when_it_was_saved(capsys, gw, logged_in):
    gw.lists_states = True
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()  # no adapter
    latest = f"mc://{trainer.model_id}/latest"
    code, out, _ = cli(capsys, "run", "info", trainer.model_id)
    assert code == 0 and "Last save" in out and "Opened" not in out
    assert latest in out
    code, out, _ = cli(capsys, "run", "info", trainer.model_id, "--json")
    run = as_json(out)
    assert run["last_checkpoint"]["tinker_path"] == latest
    assert run["last_sampler_checkpoint"] is None


def test_options_without_a_command_show_help(capsys, gw):
    assert main(["--json"]) == 2
    assert "usage: mc " in capsys.readouterr().err
    assert main([]) == 0


# --- models ------------------------------------------------------------------------------


def test_model_list(capsys, gw, logged_in):
    gw.prices = None  # a gateway without the prices route: the table as before
    gw.retired_models = ["Qwen/Qwen2-7B"]
    code, out, _ = cli(capsys, "model", "list")
    lines = out.splitlines()
    assert code == 0 and len(lines) == 4  # the header and 3 models, no title
    assert lines[0].split() == ["MODEL", "MAX", "CONTEXT", "TRAINABLE", "SAMPLEABLE"]
    assert lines[1].split() == ["Qwen/Qwen2-7B", "5120", "no", "no"]  # retired
    assert lines[3].split() == ["Qwen/Qwen3.5-4B", "5120", "yes", "yes"]
    code, out, _ = cli(capsys, "model", "list", "--json")
    rows = {m["model_name"]: m for m in as_json(out)["models"]}
    assert rows["Qwen/Qwen3.5-4B"] == {  # Tinker's SupportedModel fields
        "model_name": "Qwen/Qwen3.5-4B",
        "max_context_length": 5120,
        "trainable": True,
        "sampleable": True,
    }
    assert rows["Qwen/Qwen2-7B"]["trainable"] is False


PRICES = {
    "as_of": "2026-12-17T12:00:00Z",
    "unit": "usd_per_million_tokens",
    "models": [
        {
            "model_id": "Qwen/Qwen3.5-4B",
            "prices": {
                "prefill": "0.16500000",
                "prefill_cached": None,
                "sample": "0.50250000",
                "training": "0.36850000",
            },
        }
    ],
}


def test_model_list_shows_each_models_prices(capsys, gw, logged_in):
    gw.prices = PRICES
    code, out, _ = cli(capsys, "model", "list")
    lines = out.splitlines()
    assert code == 0
    assert lines[0].split()[-4:] == ["SAMPLE", "TRAIN", "PREFILL", "CACHED"]
    row = next(line for line in lines if line.startswith("Qwen/Qwen3.5-4B"))
    assert row.split()[-4:] == ["$0.5025", "$0.3685", "$0.165", "n/a"]
    other = next(line for line in lines if line.startswith("Qwen/Qwen3-4B"))
    assert other.split()[-4:] == ["n/a"] * 4  # nothing billable for it
    assert len(lines) == 3  # the header and two models: no note under the table

    code, out, _ = cli(capsys, "model", "list", "--json")
    body = as_json(out)
    assert body["prices"]["unit"] == "usd_per_million_tokens"
    assert body["prices"]["models"][0]["prices"]["sample"] == "0.50250000"
    assert "prices" not in body["models"][0]  # the models stay Tinker-shaped


def test_model_list_still_lists_models_when_prices_fail(capsys, gw, logged_in):
    gw.prices_status = 400  # e.g. the billing service refused: not retried
    code, out, _ = cli(capsys, "model", "list")
    assert code == 0
    row = next(line for line in out.splitlines() if line.startswith("Qwen/Qwen3.5-4B"))
    assert row.split()[-4:] == ["---"] * 4
    code, out, _ = cli(capsys, "model", "list", "--json")
    assert as_json(out)["prices"] is None


def test_rest_client_lists_prices(gw):
    from macrocosmos.post_training import PostTrainingClient

    gw.prices = PRICES
    with PostTrainingClient(
        api_key="test-key", base_url=GW, transport=gw.transport
    ) as client:
        prices = client.create_rest_client().list_prices().result()
    assert prices.unit == "usd_per_million_tokens"
    assert prices.as_of is not None
    [entry] = prices.models
    assert entry.model_id == "Qwen/Qwen3.5-4B"
    assert entry.prices["prefill_cached"] is None


def test_model_list_by_substring(capsys, gw, logged_in):
    code, out, _ = cli(capsys, "model", "list", "qwen3.5", "--json")
    assert code == 0
    assert [m["model_name"] for m in as_json(out)["models"]] == ["Qwen/Qwen3.5-4B"]
    code, out, err = cli(capsys, "model", "list", "llama")
    assert code == 1 and out == "" and "no model name contains 'llama'" in err


def test_model_list_on_a_gateway_without_the_route(capsys, gw, logged_in):
    gw.base_models_route = False
    code, out, err = cli(capsys, "model", "list")
    assert code == 1 and out == "" and "doesn't list its base models" in err


# --- colour -----------------------------------------------------------------------------


def test_colour_only_when_asked_for(capsys, gw, logged_in, trained, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)  # whatever the shell exports
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    _, out, _ = cli(capsys, "run", "list")  # not a terminal: plain
    assert "\x1b[" not in out
    monkeypatch.setenv("FORCE_COLOR", "1")
    _, out, _ = cli(capsys, "run", "list")
    assert "\x1b[1m" in out and "\x1b[36m" in out and "\x1b[32mopen" in out
    _, out, _ = cli(capsys, "run", "list", "--json")  # JSON never
    assert "\x1b[" not in out and as_json(out)["runs"]
    monkeypatch.setenv("NO_COLOR", "1")  # wins over FORCE_COLOR
    _, out, _ = cli(capsys, "run", "list")
    assert "\x1b[" not in out


def test_relative_times():
    from datetime import datetime, timedelta, timezone

    from macrocosmos.cli.output import ago

    now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    assert ago(now - timedelta(seconds=20), now) == "just now"
    assert ago(now - timedelta(minutes=1), now) == "1 minute ago"
    assert ago(now - timedelta(hours=3, minutes=5), now) == "3 hours ago"
    assert ago(now + timedelta(days=6, hours=2), now) == "in 6 days"
    assert ago(None, now) == "-"


# --- whoami ---------------------------------------------------------------------------

ME = {
    "propel_user_id": "user-1",
    "email": "dev@example.com",
    "is_macrocosmos": False,
    "macrocosmos_ignored": False,
    "orgs": [
        {"org_id": "org-a", "name": "Acme", "role": "Member", "approved": True},
        {"org_id": "org-b", "name": "Beta", "role": "Admin", "approved": False},
    ],
    "active_org_id": "org-a",
}


@pytest.fixture
def lc(monkeypatch):
    """Liquid Compute for the test gateway: records each call, answers `reply`."""
    calls = []
    state = {"status": 200, "body": ME}

    def lc_get(lc_url, path, api_key):
        calls.append((lc_url, path, api_key))
        return httpx.Response(state["status"], json=state["body"])

    monkeypatch.setattr(context, "lc_get", lc_get)
    monkeypatch.setitem(context.LC_FOR_GATEWAY, GW, "https://lc.test")
    return calls, state


def test_whoami_shows_the_keys_user_and_orgs(capsys, lc, logged_in):
    calls, _ = lc
    code, out, _ = cli(capsys, "auth", "whoami")
    assert code == 0 and "dev@example.com" in out
    assert "Acme (org-a), Member" in out and "Beta" in out and "pending" in out
    assert calls == [("https://lc.test", "/platform/whoami", "test-key")]
    code, out, _ = cli(capsys, "auth", "whoami", "--json")
    assert as_json(out) == ME


def test_whoami_without_a_key_or_with_a_refused_one_is_an_auth_error(
    capsys, lc, monkeypatch
):
    calls, state = lc
    monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_API_KEY", raising=False)
    code, _, err = cli(capsys, "auth", "whoami")
    assert code == 3 and "mc auth login" in err and calls == []
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_KEY", "bad-key")
    state["status"], state["body"] = 401, {"detail": "invalid API key"}
    code, _, err = cli(capsys, "auth", "whoami")
    assert code == 3 and "refused" in err


def test_whoami_sends_the_key_only_to_a_known_liquid_compute(capsys, lc, logged_in):
    calls, _ = lc
    code = main(["--base-url", "https://my.gateway.example", "auth", "whoami"])
    err = capsys.readouterr().err
    assert code == 1 and "isn't one" in err
    assert calls == []  # the key went nowhere


# --- review fixes ---------------------------------------------------------------------


def test_whoami_never_sends_or_shows_a_key_no_header_can_carry(capsys, lc, monkeypatch):
    calls, _ = lc
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_KEY", "lc_sec\x7fret")
    code, out, err = cli(capsys, "auth", "whoami", "--json")
    assert code == 1 and calls == []  # never sent
    assert "sec" not in out + err and "ret" not in out + err


def test_whoami_shows_no_transport_error_text(capsys, lc, logged_in, monkeypatch):
    def broken(lc_url, path, api_key):
        raise httpx.ConnectError(f"failed sending {api_key}")

    monkeypatch.setattr(context, "lc_get", broken)
    code, _, err = cli(capsys, "auth", "whoami")
    assert code == 1 and "ConnectError" in err and "test-key" not in err


def test_login_json_prompt_on_stderr_and_a_json_answer_either_way(
    capsys, gw, monkeypatch
):
    from macrocosmos.cli import commands

    credentials.store_key(GW, "test-key")
    monkeypatch.setattr(commands, "_interactive", lambda: True)
    code, out, err = cli(
        capsys, "auth", "login", "--json", stdin="n\n", monkeypatch=monkeypatch
    )
    assert code == 0 and as_json(out) == {"base_url": GW, "replaced": False}
    assert "Replace it?" in err
    code, out, _ = cli(
        capsys,
        "auth",
        "login",
        "test-key",
        "--json",
        stdin="y\n",
        monkeypatch=monkeypatch,
    )
    assert code == 0 and "credentials_file" in as_json(out)


def test_login_doesnt_replace_a_key_saved_meanwhile(capsys, gw, monkeypatch):
    real = credentials.store_key

    def saved_meanwhile(base_url, api_key, *, replace=True):
        real(base_url, "someone-elses", replace=True)  # another process, first
        return real(base_url, api_key, replace=replace)

    monkeypatch.setattr(credentials, "store_key", saved_meanwhile)
    code, _, err = cli(capsys, "auth", "login", "test-key")
    assert code == 1 and "meanwhile" in err
    assert credentials.stored_key(GW) == "someone-elses"


def test_status_json_says_which_key_was_refused(capsys, gw, monkeypatch):
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_KEY", "wrong-key")
    code, out, err = cli(capsys, "auth", "status", "--json")
    status = as_json(out)
    assert code == 3 and status["valid"] is False and status["source"] == "environment"
    assert "wrong-key" not in out + err


def test_checkpoint_info_doesnt_touch_the_session(capsys, gw, logged_in, trained):
    _, paths, _ = trained
    code, out, _ = cli(capsys, "checkpoint", "info", paths[0], "--json")
    assert code == 0 and as_json(out)["tinker_path"] == paths[0]
    # Read from the run's list: the single-record route keeps a session alive.
    assert gw.calls("GET", r"/v1/models/[^/]+/checkpoints/.+") == []


def test_download_lists_only_its_own_files(capsys, gw, logged_in, trained, tmp_path):
    _, paths, _ = trained
    (tmp_path / "notes.txt").write_text("mine")
    code, out, _ = cli(
        capsys,
        "checkpoint",
        "download",
        paths[0],
        "-o",
        str(tmp_path),
        "--force",
        "--json",
    )
    names = [f["name"] for f in as_json(out)["files"]]
    assert code == 0 and "notes.txt" not in names and names
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]


def test_a_staff_key_sees_whose_each_session_and_checkpoint_is(
    capsys, gw, logged_in, trained
):
    for n, s in enumerate(gw.sessions.values()):
        s["owner_user_id"], s["org_id"] = ("alice", "org-a") if n else ("bob", "org-b")
    code, out, _ = cli(capsys, "run", "list")
    assert code == 0 and "OWNER" in out and "alice" in out and "bob" in out
    code, out, _ = cli(capsys, "checkpoint", "list", "--json")
    rows = as_json(out)["checkpoints"]
    assert rows and all(r["owner_user_id"] in ("alice", "bob") for r in rows)


def test_one_owners_lists_have_no_owner_columns(capsys, gw, logged_in, trained):
    code, out, _ = cli(capsys, "run", "list")
    assert code == 0 and "OWNER" not in out


def test_run_info_refuses_a_sampling_session(capsys, gw, logged_in):
    with client(gw) as service:
        service.create_sampling_client(base_model=MODEL)
        [sid] = gw.sessions
        code, _, err = cli(capsys, "run", "info", sid)
    assert code == 1 and "sampling session" in err


def test_a_group_without_its_command_is_bad_usage(capsys, gw):
    code, out, err = cli(capsys, "run", "--json")
    assert code == 2 and out == "" and "list" in err and "Error" not in err


def test_an_empty_piped_key_is_an_auth_error(capsys, gw, monkeypatch):
    code, _, err = cli(capsys, "auth", "login", stdin="\n", monkeypatch=monkeypatch)
    assert code == 3 and "no API key" in err


def test_status_says_to_fix_a_refused_environment_key(capsys, gw, monkeypatch):
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_KEY", "wrong-key")
    code, _, err = cli(capsys, "auth", "status")
    assert code == 3 and "unset MACROCOSMOS_POST_TRAINING_API_KEY" in err


def test_login_doesnt_wait_out_a_credit_pause(capsys, gw):
    import time

    gw.config_status = 402  # the config read, out of credit
    start = time.monotonic()
    code, _, _ = cli(capsys, "auth", "login", "test-key")
    assert code != 0 and time.monotonic() - start < 2


def test_service_text_with_control_characters_is_shown_escaped(capsys, lc, logged_in):
    _, state = lc
    state["body"] = {**ME, "orgs": [{**ME["orgs"][0], "name": "Ac\x1b[2Jme"}]}
    code, out, _ = cli(capsys, "auth", "whoami")
    assert code == 0 and "\x1b[2J" not in out and "Ac\\x1b[2Jme" in out


def test_login_says_where_to_get_a_key(capsys, gw, monkeypatch):
    from macrocosmos.cli import commands

    monkeypatch.setattr(commands, "_interactive", lambda: True)
    monkeypatch.setattr(commands.getpass, "getpass", lambda prompt: "test-key")
    code, _, err = cli(capsys, "auth", "login")
    assert code == 0
    assert "https://platform.macrocosmos.ai" in err


# --- checkpoint push-hf ------------------------------------------------------------


class FakeHub:
    """huggingface_hub's HfApi and hf_hub_download, in memory: each repo's files,
    by branch, and every call made."""

    def __init__(self, logged_in=True):
        self.logged_in = logged_in
        self.repos = {}  # repo_id -> {"private": bool, "branches": {name: {file: bytes}}}
        self.calls = []
        self.card_error = None  # raised when the model card is read (a network failure)

    def install(self, monkeypatch):
        import huggingface_hub

        hub = self

        class HfApi:
            def whoami(self):
                if not hub.logged_in:
                    raise RuntimeError("401")
                return {"name": "me"}

            def create_repo(self, repo_id, private, exist_ok):
                hub.calls.append(("create_repo", repo_id, private))
                if "/" not in repo_id:  # the Hub puts it in the caller's namespace
                    repo_id = f"me/{repo_id}"
                hub.repos.setdefault(
                    repo_id, {"private": private, "branches": {"main": {}}}
                )
                return types.SimpleNamespace(repo_id=repo_id)

            def repo_info(self, repo_id):
                return types.SimpleNamespace(private=hub.repos[repo_id]["private"])

            def create_branch(self, repo_id, branch, exist_ok):
                hub.calls.append(("create_branch", repo_id, branch))
                hub.repos[repo_id]["branches"].setdefault(branch, {})

            def upload_folder(self, folder_path, repo_id, revision, **kw):
                if kw.get("create_pr") and revision not in (None, "main"):
                    raise ValueError("Cannot use `create_pr=True` with `revision`")
                hub.calls.append(("upload_folder", repo_id, revision, kw))
                files = {p.name: p.read_bytes() for p in Path(folder_path).iterdir()}
                hub.repos[repo_id]["branches"][revision or "main"].update(files)

        def not_found(cls):  # the Hub's own 404s, without an HTTP response
            error = cls.__new__(cls)
            Exception.__init__(error, "404")
            return error

        def hf_hub_download(repo_id, filename, revision=None, force_download=False):
            assert force_download  # never a cached card
            from huggingface_hub.errors import (
                RemoteEntryNotFoundError,
                RevisionNotFoundError,
            )

            if hub.card_error is not None:
                raise hub.card_error
            branches = hub.repos[repo_id]["branches"]
            if (revision or "main") not in branches:
                raise not_found(RevisionNotFoundError)
            files = branches[revision or "main"]
            if filename not in files:
                raise not_found(RemoteEntryNotFoundError)
            path = Path(tempfile.mkdtemp()) / filename
            path.write_bytes(files[filename])
            return str(path)

        monkeypatch.setattr(huggingface_hub, "HfApi", HfApi)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
        return self


def test_push_hf_uploads_the_adapter_with_a_model_card(
    capsys, gw, logged_in, trained, monkeypatch
):
    trainer, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    code, out, err = cli(
        capsys, "checkpoint", "push-hf", paths[0], "--repo", "me/my-adapter", "--json"
    )
    assert code == 0, err
    assert as_json(out) == {
        "checkpoint_path": paths[0],
        "repo_id": "me/my-adapter",
        "public": False,
    }
    repo = hub.repos["me/my-adapter"]
    assert repo["private"] is True
    files = repo["branches"]["main"]
    assert set(files) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "README.md",
    }
    card = files["README.md"].decode()
    assert f"macrocosmos_path: {paths[0]}" in card and "library_name: peft" in card
    assert f"base_model: {MODEL}" in card
    config = json.loads(files["adapter_config.json"])
    assert config["base_model_name_or_path"]  # filled in when the save lacks it

    # Again: the same checkpoint goes to the same repo. Another one is refused.
    code, _, _ = cli(capsys, "checkpoint", "push-hf", paths[0], "-r", "me/my-adapter")
    assert code == 0
    code, _, err = cli(capsys, "checkpoint", "push-hf", paths[1], "-r", "me/my-adapter")
    assert code == 1 and "holds another checkpoint" in err


def test_push_hf_without_a_repo_names_it_after_the_run(
    capsys, gw, logged_in, trained, monkeypatch
):
    trainer, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    code, out, _ = cli(
        capsys,
        "checkpoint",
        "push-hf",
        paths[0],
        "--public",
        "--no-model-card",
        "--json",
    )
    result = as_json(out)
    short = MODEL.split("/")[-1]
    checkpoint_id = paths[0].split("/", 3)[3]
    assert code == 0 and result["public"] is True
    # The full id the Hub gave it: the user's namespace, not a top-level repo.
    assert result["repo_id"] == f"me/macrocosmos-{short}-{trainer.model_id}"
    assert result["revision"] == checkpoint_id.replace("/", "-")
    branch = hub.repos[result["repo_id"]]["branches"][result["revision"]]
    assert "README.md" not in branch and "adapter_model.safetensors" in branch
    assert hub.repos[result["repo_id"]]["private"] is False


def test_push_hf_card_names_the_branch_it_was_uploaded_to(
    capsys, gw, logged_in, trained, monkeypatch
):
    _, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    code, out, _ = cli(capsys, "checkpoint", "push-hf", paths[0], "--json")
    result = as_json(out)
    card = hub.repos[result["repo_id"]]["branches"][result["revision"]]["README.md"]
    assert f'revision="{result["revision"]}"' in card.decode()
    assert f'adapter_id = "{result["repo_id"]}"' in card.decode()  # me/...


def test_push_hf_never_uploads_to_a_public_repo_unless_asked(
    capsys, gw, logged_in, trained, monkeypatch
):
    _, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    hub.repos["me/open"] = {"private": False, "branches": {"main": {}}}
    code, _, err = cli(capsys, "checkpoint", "push-hf", paths[0], "-r", "me/open")
    assert code == 1 and "public repo" in err and "--public" in err
    assert hub.repos["me/open"]["branches"]["main"] == {}  # nothing uploaded
    code, out, _ = cli(
        capsys, "checkpoint", "push-hf", paths[0], "-r", "me/open", "--public", "--json"
    )
    assert code == 0 and as_json(out)["public"] is True
    # Asked for public, but the repo is private: it stays so, and says so.
    hub.repos["me/closed"] = {"private": True, "branches": {"main": {}}}
    code, out, _ = cli(
        capsys,
        "checkpoint",
        "push-hf",
        paths[0],
        "-r",
        "me/closed",
        "--public",
        "--json",
    )
    assert code == 0 and as_json(out)["public"] is False


def test_push_hf_create_pr_opens_one_to_main(
    capsys, gw, logged_in, trained, monkeypatch
):
    _, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    code, out, err = cli(
        capsys, "checkpoint", "push-hf", paths[0], "--create-pr", "--json"
    )
    assert code == 0, err
    assert "revision" not in as_json(out)  # no derived branch: the PR goes to main
    [upload] = [c for c in hub.calls if c[0] == "upload_folder"]
    assert upload[2] is None and upload[3]["create_pr"] is True
    assert not [c for c in hub.calls if c[0] == "create_branch"]
    code, _, err = cli(
        capsys, "checkpoint", "push-hf", paths[0], "--create-pr", "--revision", "dev"
    )
    assert code == 1 and "pull request to main" in err


def test_push_hf_stops_when_the_card_cant_be_read(
    capsys, gw, logged_in, trained, monkeypatch
):
    """Only a missing card counts as none: a failed read could hide another
    checkpoint's card, so nothing is uploaded."""
    _, paths, _ = trained
    hub = FakeHub().install(monkeypatch)
    hub.card_error = ConnectionError("connection reset")
    code, _, err = cli(capsys, "checkpoint", "push-hf", paths[0], "-r", "me/x")
    assert code == 1 and "couldn't read me/x's model card" in err
    assert not [c for c in hub.calls if c[0] == "upload_folder"]


def test_push_hf_needs_a_hugging_face_login(
    capsys, gw, logged_in, trained, monkeypatch
):
    _, paths, _ = trained
    hub = FakeHub(logged_in=False).install(monkeypatch)
    code, _, err = cli(capsys, "checkpoint", "push-hf", paths[0], "-r", "me/x")
    assert code == 1 and "hf auth login" in err and hub.calls == []
