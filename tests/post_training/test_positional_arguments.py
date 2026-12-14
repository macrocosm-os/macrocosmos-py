"""Tinker's ServiceClient takes (user_metadata, project_id) positionally; ours
takes (api_key, base_url). Arguments in Tinker's order fail at once, clearly."""

import pytest

from macrocosmos import post_training


def test_a_project_id_in_the_base_url_position_is_refused():
    with pytest.raises(ValueError, match=r"got 'prj-1'.*project_id="):
        post_training.ServiceClient(None, "prj-1")


def test_user_metadata_in_the_api_key_position_is_refused():
    with pytest.raises(
        TypeError, match=r"api_key must be a string, got dict.*user_metadata="
    ):
        post_training.ServiceClient({"team": "a"}, "prj-1")


@pytest.mark.parametrize("base_url", [42, ["https://gw.test"]])
def test_a_base_url_that_is_not_a_string_is_refused(base_url):
    with pytest.raises(TypeError, match="base_url must be a string"):
        post_training.ServiceClient("key", base_url)


@pytest.mark.parametrize(
    "base_url",
    ["gw.test", "ftp://gw.test", "https://", "localhost:8000", "https://:443"],
)
def test_urls_without_an_http_scheme_and_host_are_refused(base_url):
    with pytest.raises(ValueError, match="base_url must be an http"):
        post_training.ServiceClient("key", base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "http://gw.test",
        "https://my-proxy.example.com",
        "http://localhost:8000",
        "http://127.0.0.1:8000/",
        " https://gw.test ",
        "",  # not given: the default gateway, as before
        None,
    ],
)
def test_custom_gateways_localhost_and_the_default_still_work(gw, base_url):
    with post_training.ServiceClient(
        "test-key", base_url, transport=gw.transport
    ) as service:
        assert service.get_server_capabilities().supported_models
