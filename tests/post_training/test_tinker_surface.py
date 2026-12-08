"""Tinker 0.41 calls Macrocosmos doesn't have yet are refused, never ignored or missing."""

import asyncio

import pytest

from macrocosmos import post_training as tinker

from .helpers import MODEL

STUBS = {
    "service": [
        "copy_weights",
        "create_custom_loss",
        "get_console_url",
    ],
    "trainer": ["get_console_url", "forward", "forward_backward_custom"],
    "sampler": ["get_sampler_handle", "compute_logprobs"],
    "rest": [
        "delete_checkpoint",
        "set_checkpoint_ttl_from_tinker_path",
        "unpublish_checkpoint_from_tinker_path",
        "copy_weights",
        "get_weights_info_by_tinker_path",
        "search_checkpoints",
        "external_weights_upload_start",
        "external_weights_upload_finish",
        "get_current_checkpoint_storage_usage",
        "list_training_runs",
        "search_sessions",
        "assign_session_project",
        "export_session_trace",
        "get_sampler",
        "whoami",
        "get_billing_usage",
        "get_audit_log",
        "get_server_capabilities",
        "list_user_checkpoints",
        "delete_checkpoint_from_tinker_path",
        "publish_checkpoint_from_tinker_path",
    ],
}
ASYNC_STUBS = {
    "service": ["get_server_capabilities_async"],
    "rest": [
        "delete_checkpoint_async",
        "set_checkpoint_ttl_from_tinker_path_async",
        "unpublish_checkpoint_from_tinker_path_async",
        "copy_weights_async",
        "get_current_checkpoint_storage_usage_async",
        "list_training_runs_async",
        "assign_session_project_async",
        "export_session_trace_async",
        "get_sampler_async",
        "get_billing_usage_async",
        "get_audit_log_async",
        "list_user_checkpoints_async",
        "delete_checkpoint_from_tinker_path_async",
        "publish_checkpoint_from_tinker_path_async",
    ],
}


@pytest.fixture
def clients(service):
    trainer = service.create_lora_training_client(MODEL).result()
    return {
        "service": service,
        "trainer": trainer,
        "sampler": trainer.save_weights_and_get_sampling_client().result(),
        "rest": service.create_rest_client(),
    }


@pytest.mark.parametrize(
    "owner,name", [(o, n) for o, names in STUBS.items() for n in names]
)
def test_a_missing_tinker_call_raises_not_supported(clients, owner, name):
    with pytest.raises(tinker.NotSupportedError, match="not supported yet"):
        getattr(clients[owner], name)("mc://any-m0/states/x")


@pytest.mark.parametrize(
    "owner,name", [(o, n) for o, names in ASYNC_STUBS.items() for n in names]
)
def test_a_missing_async_tinker_call_raises_when_awaited(clients, owner, name):
    coroutine = getattr(clients[owner], name)("mc://any-m0/states/x")
    with pytest.raises(tinker.NotSupportedError, match="not supported yet"):
        asyncio.run(coroutine)


def test_sampler_handles_are_refused_on_the_class_too():
    with pytest.raises(tinker.NotSupportedError):
        tinker.SamplingClient.from_sampler_handle("handle")


@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.save_state("s", ttl_seconds=3600),
        lambda t: t.save_state("s", user_metadata={"k": "v"}),
        lambda t: t.save_weights_for_sampler("s", ttl_seconds=3600),
        lambda t: t.save_weights_for_sampler("s", user_metadata={"k": "v"}),
        lambda t: t.save_weights_external("s", ttl_seconds=3600),
        lambda t: t.save_weights_and_get_sampling_client(retry_config=object()),
        lambda t: t.save_weights_and_get_sampling_client(record_stability_info=True),
        lambda t: t.create_sampling_client(retry_config=object()),
    ],
)
def test_tinker_options_we_dont_have_are_refused_not_ignored(clients, call):
    with pytest.raises(tinker.NotSupportedError, match="not supported yet"):
        call(clients["trainer"])


def test_options_left_at_their_defaults_pass(clients, gw):
    trainer = clients["trainer"]
    trainer.save_state("s", ttl_seconds=None, overwrite=True, user_metadata={}).result()
    trainer.save_weights_for_sampler("w", ttl_seconds=None).result()
    trainer.save_weights_and_get_sampling_client(None, None, False, "snapshot").result()


def test_another_accounts_state_is_refused(service):
    with pytest.raises(tinker.NotSupportedError, match="weights_access_token"):
        service.create_training_client_from_state(
            "mc://any-m0/states/x", weights_access_token="t"
        )


def test_resuming_on_another_base_model_is_an_error(service):
    trainer = service.create_lora_training_client(MODEL).result()
    path = trainer.save_state("s").result().path
    with pytest.raises(ValueError, match="was trained on"):
        service.create_training_client_from_state(path, base_model="Qwen/Qwen3-8B")
    resumed = service.create_training_client_from_state(path, base_model=MODEL).result()
    assert resumed.get_info().model_data.model_name == MODEL


def test_the_async_forms_of_supported_calls_work(clients):
    trainer, sampler = clients["trainer"], clients["sampler"]

    async def run():
        info = await trainer.get_info_async()
        base = await sampler.get_base_model_async()
        made = await trainer.create_sampling_client_async()
        return info, base, made

    info, base, made = asyncio.run(run())
    assert info.model_data.model_name == base == MODEL
    assert isinstance(made, tinker.SamplingClient)


def test_telemetry_is_none(clients):
    for owner in ("service", "trainer", "sampler", "rest"):
        assert clients[owner].get_telemetry() is None
