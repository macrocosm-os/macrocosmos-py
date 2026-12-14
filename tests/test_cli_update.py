"""`mc update`: finds the newest release on PyPI and upgrades only installs it
can safely change; elsewhere it says what to run."""

import json
from pathlib import Path

import pytest

import macrocosmos
from macrocosmos.cli import update as up
from macrocosmos.cli.main import main


def releases(**versions):
    """PyPI's JSON: each version's files (yanked=True marks them all yanked)."""
    return {
        "releases": {
            v: [] if state == "empty" else [{"yanked": state == "yanked"}]
            for v, state in versions.items()
        }
    }


PYPI = releases(
    **{"3.1.0": "ok", "3.2.0b8": "ok", "3.2.0b9": "ok", "3.2.0": "ok", "3.3.0a1": "ok"}
)


# --- choosing the version ----------------------------------------------------------


def test_newest_stable_skips_pre_releases_yanked_and_empty_ones():
    data = releases(
        **{"3.1.0": "ok", "3.2.0": "yanked", "3.1.5": "empty", "3.3.0b1": "ok"}
    )
    assert up.newest(data, pre=False) == "3.1.0"
    assert up.newest(data, pre=True) == "3.3.0b1"
    assert up.newest(releases(), pre=True) is None
    assert up.newest(releases(**{"not-a-version": "ok"}), pre=True) is None


def test_a_beta_gets_pre_releases_and_a_stable_copy_doesnt_unless_asked():
    assert up.wants_pre("3.2.0b9", asked=False)
    assert not up.wants_pre("3.2.0", asked=False)
    assert up.wants_pre("3.2.0", asked=True)


# --- how it was installed ------------------------------------------------------------


def venv(tmp_path, *marks):
    prefix = tmp_path / "env"
    prefix.mkdir(parents=True)
    for mark in marks:
        target = prefix / mark
        if "." in mark:
            target.write_text("")
        else:
            target.mkdir()
    return prefix


def detect(prefix, base=Path("/usr"), **kw):
    kw.setdefault("editable", False)
    kw.setdefault("which", lambda name: f"/bin/{name}")
    return up.detect(
        "3.2.0", False, prefix=prefix, base_prefix=base, executable="/env/python", **kw
    )


def test_a_venv_with_pip_is_upgraded_with_its_own_pip(tmp_path):
    got = detect(venv(tmp_path), has_pip=True)
    assert got.kind == "pip"
    assert got.command == [
        "/env/python",
        "-m",
        "pip",
        "install",
        "-U",
        "macrocosmos==3.2.0",
    ]


def test_a_venv_without_pip_is_upgraded_with_uv_pip(tmp_path):
    got = detect(venv(tmp_path), has_pip=False)
    assert got.command[:5] == ["uv", "pip", "install", "--python", "/env/python"]
    assert (
        detect(venv(tmp_path / "b"), has_pip=False, which=lambda _: None).command
        is None
    )


def test_uv_tool_and_pipx_installs_use_their_own_tool(tmp_path):
    # The newest: upgrade, which keeps how the tool was installed (--with, ranges).
    uv_tool = detect(venv(tmp_path / "u", "uv-receipt.toml"))
    assert uv_tool.kind == "uv tool"
    assert uv_tool.command == ["uv", "tool", "upgrade", "macrocosmos"]
    pipx = detect(venv(tmp_path / "p", "pipx_metadata.json"))
    assert pipx.command == ["pipx", "upgrade", "macrocosmos"]
    no_pipx = detect(venv(tmp_path / "q", "pipx_metadata.json"), which=lambda _: None)
    assert no_pipx.command is None
    # A given version is installed over it.
    given = detect(venv(tmp_path / "g", "uv-receipt.toml"), newest=False)
    assert given.command == [
        "uv",
        "tool",
        "install",
        "--reinstall",
        "macrocosmos==3.2.0",
    ]
    pre = up.detect(
        "3.3.0b1",
        True,
        prefix=venv(tmp_path / "pre", "uv-receipt.toml"),
        base_prefix=Path("/usr"),
        editable=False,
        which=lambda name: name,
    )
    assert pre.command == [
        "uv",
        "tool",
        "upgrade",
        "macrocosmos",
        "--prerelease",
        "allow",
    ]


@pytest.mark.parametrize(
    ("setup", "kind", "says"),
    [
        ("source", "source", "git pull"),
        ("conda", "conda", "python -m pip install -U"),
        ("system", "system", "virtual environment"),
        ("uv project", "uv project", 'uv add "macrocosmos==3.2.0"'),
    ],
)
def test_installs_it_doesnt_own_get_advice_and_no_command(tmp_path, setup, kind, says):
    prefix = venv(tmp_path, "conda-meta") if setup == "conda" else venv(tmp_path)
    base = prefix if setup == "system" else Path("/usr")
    if setup == "uv project":
        (tmp_path / "uv.lock").write_text("")
    got = detect(prefix, base, editable=setup == "source", has_pip=True)
    assert (got.kind, got.command) == (kind, None)
    assert says in got.advice


# --- the command ---------------------------------------------------------------------


@pytest.fixture
def pypi(monkeypatch):
    monkeypatch.setattr(macrocosmos, "__version__", "3.2.0b8")
    monkeypatch.setattr(up, "fetch_releases", lambda: PYPI)
    ran = []
    monkeypatch.setattr(up, "run", lambda command, quiet: ran.append(command) or 0)
    monkeypatch.setattr(up, "installed_version", lambda executable=None: None)
    monkeypatch.setattr(
        up,
        "detect",
        lambda target, pre, **kw: up.Install(
            "pip", ["pip", "install", f"macrocosmos=={target}"], "pip ..."
        ),
    )
    return ran


def test_check_says_what_is_newer_and_changes_nothing(capsys, pypi):
    assert main(["update", "--check"]) == 0
    assert (
        "3.2.0b8 -> 3.3.0a1 is available" in capsys.readouterr().out
    )  # a beta: pre too
    assert pypi == []


def test_yes_runs_the_upgrade(capsys, pypi):
    assert main(["update", "--yes", "--json"]) == 0
    assert pypi == [["pip", "install", "macrocosmos==3.3.0a1"]]
    assert json.loads(capsys.readouterr().out)["updated"] is True


def test_mc_dash_dash_update_is_the_same_command(capsys, pypi):
    assert main(["--update", "--yes"]) == 0
    assert pypi == [["pip", "install", "macrocosmos==3.3.0a1"]]


def test_without_yes_it_asks_and_respects_no(capsys, pypi, monkeypatch):
    from macrocosmos.cli import commands

    monkeypatch.setattr(commands, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    assert main(["update"]) == 1
    assert pypi == []
    monkeypatch.setattr("builtins.input", lambda *a: "")
    assert main(["update"]) == 0
    assert len(pypi) == 1


def test_a_script_without_yes_is_told_to_pass_it(capsys, pypi, monkeypatch):
    from macrocosmos.cli import commands

    monkeypatch.setattr(commands, "_interactive", lambda: False)
    assert main(["update"]) == 1
    assert "--yes" in capsys.readouterr().err
    assert pypi == []


def test_up_to_date_and_stable_copies(capsys, pypi, monkeypatch):
    monkeypatch.setattr(macrocosmos, "__version__", "3.2.0")
    assert main(["update", "--check"]) == 0
    assert (
        "3.2.0 is already installed" in capsys.readouterr().out
    )  # 3.3.0a1 is a pre-release
    assert main(["update", "--check", "--pre"]) == 0
    assert "3.3.0a1 is available" in capsys.readouterr().out


def test_an_install_it_cant_change_gets_advice_not_a_run(capsys, pypi, monkeypatch):
    monkeypatch.setattr(
        up,
        "detect",
        lambda target, pre, **kw: up.Install("uv project", None, "uv add ..."),
    )
    assert main(["update", "--yes"]) == 0
    assert "uv add ..." in capsys.readouterr().out
    assert pypi == []


def test_a_failed_upgrade_or_an_unreachable_pypi_is_an_error(capsys, pypi, monkeypatch):
    monkeypatch.setattr(up, "run", lambda command, quiet: 1)
    assert main(["update", "--yes"]) == 1
    assert "the update failed" in capsys.readouterr().err

    def offline():
        raise OSError("no network")

    monkeypatch.setattr(up, "fetch_releases", offline)
    assert main(["update", "--check"]) == 1
    assert "couldn't check PyPI" in capsys.readouterr().err


def test_a_given_version_is_installed_even_if_older(capsys, pypi):
    assert main(["update", "3.1.0", "--yes"]) == 0
    assert pypi == [["pip", "install", "macrocosmos==3.1.0"]]


def test_a_given_version_already_installed_or_missing(capsys, pypi):
    assert main(["update", "3.2.0b8"]) == 0
    assert "macrocosmos 3.2.0b8 is already installed." in capsys.readouterr().out
    assert main(["update", "9.9.9", "--yes"]) == 1
    assert "isn't on PyPI" in capsys.readouterr().err
    assert pypi == []


def test_a_uvx_run_is_never_changed(tmp_path):
    prefix = tmp_path / ".cache" / "uv" / "archive-v0" / "AbC123"
    prefix.mkdir(parents=True)
    got = detect(prefix, has_pip=False)
    assert (got.kind, got.command) == ("uvx", None)
    assert "macrocosmos@latest" in got.advice


def test_an_update_that_didnt_take_says_so(capsys, pypi, monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda executable=None: "3.2.0b8")
    assert main(["update", "--yes"]) == 1
    assert "3.2.0b8 is still installed" in capsys.readouterr().err


def test_the_question_goes_to_stderr_so_json_stays_clean(capsys, pypi, monkeypatch):
    from macrocosmos.cli import commands

    monkeypatch.setattr(commands, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    assert main(["update", "--json"]) == 0
    captured = capsys.readouterr()
    assert "Proceed?" in captured.err
    assert json.loads(captured.out)["updated"] is True


def test_dash_dash_update_after_a_command_is_not_the_alias(capsys, pypi):
    with pytest.raises(SystemExit) as e:
        main(["run", "list", "--update"])
    assert e.value.code == 2  # bad usage of `run list`, not an update
    assert pypi == []
    assert main(["--json", "--update", "--check"]) == 0
