"""An in-memory gateway that follows the `/v1` contract.

Plug it into a client with `ServiceClient(api_key="test-key", transport=gw.transport)`.
Jobs finish after `polls_until_done` polls. `restart_trainer()` makes the next
optim_step ask for a replay, as a restarted trainer does.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

MAX_BODY = 16 * 1024


_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"  # a save's name, as the gateway takes it


class FakeGateway:
    def __init__(
        self,
        *,
        models=("Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B"),
        polls_until_done: int = 1,
        api_key: str = "test-key",
        max_body: int = MAX_BODY,
        inline_logprobs_bytes: Optional[int] = None,
    ) -> None:
        # What GET /v1/client/config answers, as the real gateway does.
        self.client_config: Dict[str, Any] = {
            "max_request_bytes": 5 << 20,
            "max_inflight_bytes": 50 << 20,
        }
        # Log-probs bigger than this come back as `logprobs_url`, as the trainer does.
        self.inline_logprobs_bytes = inline_logprobs_bytes
        self.task_data: Dict[str, bytes] = {}
        # True: finished samples come back as `result_url`, as a result too big for
        # the pool does.
        self.store_results = False
        self.max_body = max_body  # bigger requests get the ingress's HTML 413
        # Prompt tokens each sample reports from the prefix cache.
        self.cached_tokens = 0
        # forward_backward bodies the trainer turns down (a test sets this).
        self.reject = lambda body: False
        self.models = list(models)
        self.retired_models: List[
            str
        ] = []  # listed by GET /v1/base_models, not openable
        # Base model -> its tokenizer's (repo, revision), when not its own repo.
        self.tokenizers: Dict[str, Any] = {}
        self.names_tokenizers = True  # False: a gateway that sends no tokenizer fields
        self.max_context_length = 5120  # the samplers' --max-model-len
        self.base_models_route = True  # False: a gateway from before the route (404)
        # GET /v1/base_models/prices: None is a gateway from before the route (404);
        # a status (503: the billing service is down) fails it.
        self.prices: Optional[Dict[str, Any]] = {
            "as_of": "2026-12-17T12:00:00Z",
            "unit": "usd_per_million_tokens",
            "models": [],
        }
        self.prices_status: Optional[int] = None
        self.moves_sessions = (
            True  # False: a gateway without PATCH /v1/sessions/{id} (405)
        )
        # True: GET .../checkpoints lists saved states too, as `training` (the gateway
        # lists them): each save_state, and `latest` once the model has a trainer.
        self.lists_states = False
        self.polls_until_done = polls_until_done
        self.api_key = api_key
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.requests: List[httpx.Request] = []
        # Results the client said it has (`DELETE` on a poll route), as paths. Sent
        # in the background, so not in `requests`, and no injected failure is theirs.
        self.released: List[str] = []
        self.release_status = 204  # 405: a gateway without the route
        self.trainer: Dict[str, Dict[str, Any]] = {}  # model_id -> {step, pending}
        self.states: Dict[str, int] = {}  # save_state's path -> the step it saved
        self.loads: List[Dict[str, Any]] = []  # load_state calls the trainer ran
        self._ids = itertools.count(1)
        self._restart_next = False
        self._fail_next: List[Optional[int]] = []
        # The next requests raise these transport errors before the gateway sees them.
        self.raise_next: List[BaseException] = []
        self._rng = random.Random(0)  # made-up losses and samples, the same every run
        # The next sampling calls fail with these: (error, retryable flag or None).
        self.fail_next_samples: List[Any] = []
        self.pin_adapters = True  # False: samplers answer with their newest adapter
        self.hold: set = set()  # ops whose new jobs stay pending until release()
        # The gateway's extra fields on a pending job's poll,
        # e.g. {"phase": "waiting_for_capacity", "ahead": 2}.
        self.pending_job: dict = {}
        # A finished training job answers once (the gateway removes it shortly
        # after a read); `jobs` keeps what it answered, for tests to look at.
        self.forget_read_jobs = True
        self.read_jobs: set = set()
        self.adapters: Dict[str, Dict[str, bytes]] = {}  # mc:// path -> files
        self.adapter_sha256: Dict[str, Dict[str, str]] = {}
        self.storage_requests: List[httpx.Request] = []
        # Uploaded adapters, by id: the body each was started with, its file once
        # it is PUT, and whether it was finished.
        self.uploads: Dict[str, Dict[str, Any]] = {}
        # Statuses storage answers the next PUTs with; None: it takes the file and
        # its reply is lost.
        self.fail_puts: List[Optional[int]] = []
        # True: requests that add work get 402, as the real credit check answers
        # an org with no credit. Reads and closing a session still pass.
        self.out_of_credit = False
        self.credit_detail = "this org is out of credit; add credit to continue"
        # A status for GET /v1/client/config, as a custom gateway might answer.
        self.config_status: Optional[int] = None
        self.config_delay_s = 0.0  # a slow GET /v1/client/config
        self.sampling_delay_s = 0.0  # a slow POST /v1/sampling
        # Set: GET /v1/sampling/{handle} waits until it's set (an open poll).
        self.poll_gate: Optional[threading.Event] = None
        # True: the next sampling batch stays unfinished until release_samples(),
        # as a request at the back of a sampler's queue does.
        self.hold_next_sample = False
        # Batches whose first prompt is one of these stay unfinished too: a test
        # holds exactly the request it means, whatever order requests arrive in.
        self.hold_prompts: set = set()
        # Sampling POSTs to turn away with 429 and Retry-After, by first prompt:
        # {prompt: [retry-after seconds, ...]}, one per POST, in order.
        self.refuse_prompts: Dict[tuple, List[float]] = {}
        self.held_batches: set = set()
        # (method, path pattern): the next matching request is handled, then its reply
        # is lost on the way back, as when the connection drops after the gateway took it.
        self.lose_reply_next: List[Any] = []
        # The next finished sampling batches read: 410, as the gateway answers once it
        # has released results whose first answer never arrived.
        self.results_gone_next = 0
        # True: the replica that answers is an older build than the config said
        # (a rolling deploy, a rollback): it ignores `batch_id`, refuses `session_id`.
        self.old_build = False
        # False: a gateway from before `max_context_length`, which refuses it.
        self.takes_context_length = True
        self.takes_images = True  # False: a gateway from before `images`
        # The org's projects, name -> id; None: a gateway from before projects.
        self.projects: Optional[Dict[str, str]] = None
        self.transport = httpx.MockTransport(self._handle)

    # --- test controls -------------------------------------------------------

    def restart_trainer(self) -> None:
        self._restart_next = True

    def fail_next(self, *statuses: Optional[int]) -> None:
        """Answer the next requests with these statuses; `None` lets one through.
        The limits read (GET /v1/client/config) is never failed: when a client
        makes it depends on what it does first, not on the test."""
        self._fail_next.extend(statuses)

    def release(self) -> None:
        """Let held jobs finish."""
        self.hold.clear()
        for job in self.jobs.values():
            job["held"] = False

    def calls(self, method: str, pattern: str) -> List[httpx.Request]:
        return [
            r
            for r in self.requests
            if r.method == method and re.fullmatch(pattern, r.url.path)
        ]

    # --- routing --------------------------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage.test":
            return self._storage(request)
        if request.method == "DELETE":
            self.released.append(request.url.path)
            return httpx.Response(self.release_status)
        if self.raise_next and request.url.path != "/v1/client/config":
            raise self.raise_next.pop(0)  # never reached the gateway: not recorded
        self.requests.append(request)
        if self._fail_next and request.url.path != "/v1/client/config":
            status = self._fail_next.pop(0)
            if status is not None:
                detail = self.credit_detail if status == 402 else "injected failure"
                return _err(status, detail)
        if len(request.content) > self.max_body:
            return httpx.Response(413, text="<html>413 Request Entity Too Large</html>")
        if request.headers.get("x-api-key") != self.api_key:
            return _err(401, "invalid API key")
        if (
            self.out_of_credit
            and request.method == "POST"
            and not request.url.path.endswith("/close")
        ):
            return _err(402, self.credit_detail)
        body = json.loads(request.content) if request.content else None
        path, method = request.url.path, request.method
        for pattern, verb, fn in self._routes():
            m = re.fullmatch(pattern, path)
            if m and verb == method:
                response = fn(body, *m.groups())
                for lost in self.lose_reply_next:
                    if lost[0] == method and re.fullmatch(lost[1], path):
                        self.lose_reply_next.remove(lost)
                        raise httpx.RemoteProtocolError(
                            "Server disconnected without sending a response.",
                            request=request,
                        )
                return response
        return _err(404, "Not Found")

    def _routes(self):
        return [
            (r"/v1/client/config", "GET", self._client_config),
            (r"/v1/base_models", "GET", self._base_models),
            (r"/v1/base_models/prices", "GET", self._prices),
            (r"/v1/sessions", "POST", self._open),
            (r"/v1/sessions", "GET", self._list_sessions),
            (r"/v1/sessions/([^/]+)", "GET", self._get_session),
            (r"/v1/sessions/([^/]+)", "PATCH", self._move_session),
            (r"/v1/sessions/([^/]+)/close", "POST", self._close),
            (r"/v1/sessions/([^/]+)/models", "POST", self._create_model),
            (r"/v1/models/([^/]+)", "GET", self._model_info),
            (
                r"/v1/models/([^/]+)/(forward_backward|optim_step|save_weights_for_sampler|save_state|load_state)",
                "POST",
                self._op,
            ),
            (r"/v1/training/([^/]+)", "GET", self._job),
            (r"/v1/models/([^/]+)/checkpoints", "GET", self._checkpoints),
            (
                r"/v1/models/([^/]+)/checkpoints/(.+)/download_urls",
                "GET",
                self._download_urls,
            ),
            (r"/v1/models/([^/]+)/checkpoints/(.+)", "GET", self._one_checkpoint),
            (r"/v1/adapters", "POST", self._start_upload),
            (r"/v1/adapters/([^/]+)/finish", "POST", self._finish_upload),
            (r"/v1/adapters/([^/]+)", "GET", self._get_upload),
            (r"/v1/sampling", "POST", self._infer),
            (r"/v1/sampling/([^/]+)", "GET", self._job_results),
        ]

    # --- sessions --------------------------------------------------------------

    def _base_models(self, _body):
        if not self.base_models_route:
            return _err(404, "Not Found")
        rows = [{"model_id": m, "available": True} for m in self.models]
        rows += [{"model_id": m, "available": False} for m in self.retired_models]
        for row in rows:
            row["max_context_length"] = self.max_context_length
            row.update(self._tokenizer_fields(row["model_id"]))
        return _ok(sorted(rows, key=lambda r: r["model_id"]))

    def _tokenizer_fields(self, base_model):
        if not self.names_tokenizers:
            return {}
        repo, revision = self.tokenizers.get(base_model, (base_model, None))
        return {"tokenizer_id": repo, "tokenizer_revision": revision}

    def _prices(self, _body):
        if self.prices is None:
            return _err(404, "Not Found")
        if self.prices_status is not None:
            return _err(self.prices_status, "prices are unavailable; try again")
        return _ok(self.prices)

    def _client_config(self, _body):
        time.sleep(self.config_delay_s)
        if self.config_status is not None:
            return _err(self.config_status, self.credit_detail)
        return _ok(self.client_config)

    def _takes(self, capability):
        return bool(self.client_config.get(capability)) and not self.old_build

    def _open(self, body):
        if "session_id" in body and not self._takes("client_session_id"):
            # SessionOpen refuses unknown fields, as FastAPI words it.
            detail = [
                {
                    "type": "extra_forbidden",
                    "loc": ["body", "session_id"],
                    "msg": "Extra inputs are not permitted",
                }
            ]
            return httpx.Response(422, json={"detail": detail})
        project = None
        if "project_id" in body or "project_name" in body:
            if self.projects is None:  # a gateway from before projects
                field = "project_id" if "project_id" in body else "project_name"
                return _err(
                    422,
                    [
                        {
                            "type": "extra_forbidden",
                            "loc": ["body", field],
                            "msg": "Extra inputs are not permitted",
                        }
                    ],
                )
            if "project_id" in body and "project_name" in body:
                return _err(422, "send project_id or project_name, not both")
            project = (
                body["project_id"]
                if body.get("project_id") in self.projects.values()
                else self.projects.get(body.get("project_name"))
            )
            if project is None:  # as the gateway words it: the name, in the message
                wanted = body.get("project_name") or body.get("project_id")
                return _err(422, f"project {wanted!r} not found in your organization")
        if body["base_model"] not in self.models:
            return _err(422, f"base model {body['base_model']} is not registered")
        sid = body.get("session_id") or f"pts-{next(self._ids):024x}"
        req = {
            "max_output_tokens": None,
            "max_lora_rank": None,
            **body["requirements"],
        }
        if sid in self.sessions:  # the client's id again: the same open, or a 409
            s = self.sessions[sid]
            if (s["base_model"], s["requirements"], s["project_id"]) != (
                body["base_model"],
                req,
                project,
            ):
                return _err(409, f"session id {sid} is taken")
            return _ok(s, 201)
        self.sessions[sid] = {
            "session_id": sid,
            "state": "open",
            "base_model": body["base_model"],
            "requirements": req,
            "opened_at": f"2026-12-02T10:{len(self.sessions):02d}:00Z",
            "closed_at": None,
            "org_id": "org-test",
            "project_id": project,
            "model": None,
        }
        return _ok(self.sessions[sid], 201)

    def _close(self, _body, sid):
        if sid not in self.sessions:
            return _err(404, "session not found")
        self.sessions[sid]["state"] = "closed"
        return _ok(self.sessions[sid])

    # The real one takes ?state=open|all; this one lists all of them.
    def _list_sessions(self, _body):
        public = [_public(s) for s in self.sessions.values()]
        return _ok(sorted(public, key=lambda s: s["opened_at"], reverse=True))

    def _get_session(self, _body, sid):
        s = self._session(sid)
        if s is None:
            return _err(404, "session not found")
        return _ok(_public(s))

    def _move_session(self, body, sid):
        if not self.moves_sessions:
            return _err(405, "Method Not Allowed")
        s = self._session(sid)
        if s is None:
            return _err(404, "session not found")
        s["project_id"] = body["project_id"]
        return _ok(_public(s))

    def _session(self, sid) -> Optional[Dict[str, Any]]:
        return self.sessions.get(sid)

    # --- training --------------------------------------------------------------

    def _create_model(self, body, sid):
        s = self._session(sid)
        if s is None:
            return _err(404, "session not found")
        if s["state"] == "closed":
            return _err(409, "session is closed")
        if set(body) != {"lora"}:  # the model comes from the session
            return _err(422, "extra fields: " + ", ".join(sorted(set(body) - {"lora"})))
        if body["lora"]["rank"] != s["requirements"]["max_lora_rank"]:
            return _err(422, "lora.rank must equal the session's max_lora_rank")
        model_id = f"{sid}-m0"
        handle = f"{model_id}.0"
        s["model"] = model_id
        self.trainer[model_id] = {"step": 0, "pending": 0}
        self._queue(
            handle, {"base_model": s["base_model"], "lora": body["lora"], "step": 0}
        )
        return _ok({"model_id": model_id, "handle": handle}, 202)

    def _model_info(self, _body, model_id):
        sid = model_id.rsplit("-m", 1)[0]
        s = self._session(sid)
        if s is None or s["model"] != model_id:
            return _err(404, "model not found")
        return _ok(
            {
                "model_id": model_id,
                "model_name": s["base_model"],
                "is_lora": True,
                "lora_rank": s["requirements"]["max_lora_rank"],
                "model_data": {
                    "model_name": s["base_model"],
                    **self._tokenizer_fields(s["base_model"]),
                },
            }
        )

    def _op(self, body, model_id, op):
        sid = model_id.rsplit("-m", 1)[0]
        s = self._session(sid)
        if s is None or s["model"] != model_id:
            return _err(404, "model not found")
        if s["state"] == "closed":
            return _err(409, "session is closed")
        handle = f"{model_id}.{body['seq_id']}"
        if handle in self.jobs:  # a reused seq_id returns the old job
            return _ok({"handle": handle}, 202)
        t = self.trainer[model_id]
        if op == "forward_backward":
            if (refusal := self._check_images("data", body["data"])) is not None:
                return refusal
        if op == "load_state":
            return self._load_state(body, model_id, s, t, handle)
        if op == "forward_backward" and self.reject(body):
            # The trainer turns it down: the job fails and adds no gradients.
            self._queue(handle, None)
            self.jobs[handle].update(
                state="failed", error="ValueError: the trainer turned this request down"
            )
            return _ok({"handle": handle}, 202)
        if op == "forward_backward":
            for d in body["data"]:
                assert all(len(v) == len(d["tokens"]) for v in d["inputs"].values()), (
                    "input lengths must match tokens"
                )
            t["pending"] += 1
            n_tokens = sum(len(d["tokens"]) for d in body["data"])
            result = {
                "metrics": {
                    "loss:sum": round(self._rng.uniform(0.5, 2.0) * n_tokens, 3),
                    "clip_frac:mean": 0.1,
                },
                "logprobs": [[-1.0] * len(d["tokens"]) for d in body["data"]],
            }
            rows = json.dumps(result["logprobs"]).encode()
            if (
                self.inline_logprobs_bytes is not None
                and len(rows) > self.inline_logprobs_bytes
            ):
                key = f"task_data/{handle}.out.json"
                self.task_data[key] = rows
                del result["logprobs"]
                result["logprobs_url"] = f"https://storage.test/{key}?sig=fake"
        elif op == "optim_step":
            if self._restart_next:  # the trainer restarted and lost the gradients
                self._restart_next = False
                t["pending"] = 0
            if t["step"] == body["at_step"] + 1 and t["pending"] == 0:
                result = {"step": t["step"], "metrics": {}, "already": True}
            elif t["step"] != body["at_step"]:
                # As the trainer: a step meant for another step number fails.
                self._queue(handle, None)
                self.jobs[handle].update(
                    state="failed",
                    error=f"TrainerRestarted: the trainer is at step {t['step']}, "
                    f"the client at {body['at_step']}",
                )
                return _ok({"handle": handle}, 202)
            elif t["pending"] != body["pending"]:
                result = {"replay": True, "have": t["pending"], "step": t["step"]}
                t["pending"] = 0
            else:
                t["step"] += 1
                t["pending"] = 0
                result = {
                    "step": t["step"],
                    "metrics": {"grad_norm:mean": 0.42, "learning_rate:mean": 1e-4},
                }
        elif op == "save_state":
            if not re.fullmatch(_NAME, body.get("name") or ""):
                return _err(422, "name: bad state name")
            path = f"mc://{model_id}/states/{body['name']}"
            self.states[path] = t["step"]
            result = {"path": path}
        else:
            suffix = (
                f"named/{body['name']}"
                if body.get("name")
                else f"rollout-{body['seq_id']}"
            )
            result = {
                "path": f"mc://{model_id}/adapters/{suffix}",
                "version": t["step"],
            }
            self._store_adapter(result["path"])
        self._queue(handle, result, held=op in self.hold)
        return _ok({"handle": handle}, 202)

    def _load_state(self, body, model_id, s, t, handle):
        """As the gateway: the state's model must be the caller's, on the same base
        model and rank; another model's state must exist (404), this model's is
        found when the job runs (the trainer runs the model's calls in order)."""
        if (body.get("path") or "").startswith("mc://uploads/"):
            up = json.loads(self._get_upload(None, body["path"][13:]).content)
            if up.get("lora_rank") != s["requirements"]["max_lora_rank"]:
                return _err(409, "the adapter's LoRA rank is not this model's")
            self.loads.append(body)
            t["step"], t["pending"] = 0, 0
            self._queue(handle, {"step": 0, "lora": {"rank": up["lora_rank"]}})
            return _ok({"handle": handle}, 202)
        m = re.fullmatch(
            rf"mc://({_NAME})/(latest|states/{_NAME})", body.get("path") or ""
        )
        if m is None:
            return _err(422, "not a saved state")
        source_id, state_id = m.groups()
        source = self._session(source_id.rsplit("-m", 1)[0])
        if source is None or source["model"] != source_id:
            return _err(404, "model not found")
        if source["base_model"] != s["base_model"]:
            return _err(
                409,
                f"the state is of {source['base_model']}, this model is {s['base_model']}",
            )
        rank, source_rank = (
            s["requirements"]["max_lora_rank"],
            source["requirements"]["max_lora_rank"],
        )
        if source_rank != rank:
            return _err(
                409, f"the state's LoRA rank is {source_rank}, this model's is {rank}"
            )
        step = (
            self.trainer[source_id]["step"]
            if state_id == "latest"
            else self.states.get(body["path"])
        )
        if step is None:
            if source_id != model_id:
                return _err(404, "state not found")
            self._queue(handle, None)
            self.jobs[handle].update(
                state="failed",
                error=f"FileNotFoundError: no trainer state saved under {state_id!r}",
            )
            return _ok({"handle": handle}, 202)
        self.loads.append({"model_id": model_id, **body})
        t.update(step=step, pending=0)
        self._queue(
            handle,
            {"step": step, "lora": {"rank": rank}},
            held="load_state" in self.hold,
        )
        return _ok({"handle": handle}, 202)

    def _job(self, _body, handle):
        job = self.jobs.get(handle)
        if job is None or handle in self.read_jobs:
            return _err(404, "job not found")
        job["polls"] += 1
        if job["polls"] < self.polls_until_done or job.get("held"):
            return _ok(
                {"state": "pending", "result": None, "error": None, **self.pending_job}
            )
        if self.forget_read_jobs:
            self.read_jobs.add(handle)
        return _ok(
            {
                "state": job.get("state", "done"),
                "result": job["result"],
                "error": job.get("error"),
            }
        )

    # --- sampling --------------------------------------------------------------

    def _check_images(self, where, items):
        """The gateway's 422 for `images`, or None: each names a run of one token."""
        for i, item in enumerate(items):
            if "images" in item and not self.takes_images:
                loc = ["body", where, i, "images"]
                msg = "Extra inputs are not permitted"
                return _err(422, [{"type": "extra_forbidden", "loc": loc, "msg": msg}])
            tokens = item.get("tokens") or item.get("prompt_tokens")
            for image in item.get("images", []):
                assert set(image) == {"offset", "length", "format", "data"}
                run = tokens[image["offset"] : image["offset"] + image["length"]]
                assert len(run) == image["length"] and len(set(run)) == 1
        return None

    def _infer(self, body):
        time.sleep(self.sampling_delay_s)
        refusals = self.refuse_prompts.get(tuple(body["prompts"][0]["prompt_tokens"]))
        if refusals:
            response = _err(429, "too many samples")
            response.headers["retry-after"] = f"{refusals.pop(0):g}"
            return response
        # Strict on other fields, so a misspelt one fails a test (the real
        # SamplingRequest ignores it; SamplePrompt refuses it).
        if not self._takes("client_batch_id"):
            # SamplingRequest ignores fields it doesn't know: the id is dropped.
            body = {k: v for k, v in body.items() if k != "batch_id"}
        if (refusal := self._check_images("prompts", body["prompts"])) is not None:
            return refusal
        for i, p in enumerate(body["prompts"]):
            if "max_context_length" not in p:
                continue
            if not self.takes_context_length:  # SamplePrompt forbids extra fields
                loc = ["body", "prompts", i, "max_context_length"]
                msg = "Extra inputs are not permitted"
                return _err(422, [{"type": "extra_forbidden", "loc": loc, "msg": msg}])
            if p["max_context_length"] <= len(p["prompt_tokens"]):  # as the gateway
                return _err(422, "max_context_length leaves no room for a completion")
        if set(body) - {
            "session_id",
            "prompts",
            "adapter_version",
            "batch_id",
        }:
            extra = set(body) - {"session_id", "prompts", "adapter_version", "batch_id"}
            return _err(422, "extra fields: " + ", ".join(sorted(extra)))
        forbidden = [  # SamplePrompt forbids extra fields, each its own error
            {
                "type": "extra_forbidden",
                "loc": ["body", "prompts", i, k],
                "msg": "Extra inputs are not permitted",
            }
            for i, p in enumerate(body["prompts"])
            for k in sorted(set(p) - SAMPLE_PROMPT_FIELDS)
        ]
        if forbidden:
            return _err(422, forbidden)
        for i, p in enumerate(body["prompts"]):
            if p.get("images") and p.get("prompt_logprobs"):  # as SamplePrompt (#335)
                msg = "Value error, prompt_logprobs are not served for a prompt with images"
                loc = ["body", "prompts", i]
                return _err(422, [{"type": "value_error", "loc": loc, "msg": msg}])
        s = self._session(body["session_id"])
        if s is None:
            return _err(404, "session not found")
        if s["state"] == "closed":
            return _err(409, "session is closed")
        if body.get("batch_id"):  # the client's id: a resend gets the batch it made
            handle = f"{body['session_id']}.{body['batch_id']}.{len(body['prompts'])}"
            if handle in self.jobs:
                return _ok({"handle": handle, "n": len(body["prompts"])}, 202)
        else:
            handle = f"batch{next(self._ids)}.{len(body['prompts'])}"
        first = tuple(body["prompts"][0]["prompt_tokens"])
        if self.hold_next_sample or first in self.hold_prompts:
            self.hold_next_sample = False
            self.held_batches.add(handle)
        asked = body.get("adapter_version")
        if (
            asked is not None
            and f"mc://{s['model']}/adapters/rollout-{asked}" not in self.adapters
        ):
            # As the sampler: it loads unnamed saves only, by their number.
            handle = f"batch{next(self._ids)}.{len(body['prompts'])}"
            error = f"no finished adapter save rollout-{asked} for session {body['session_id']}"
            self.jobs[handle] = {
                "polls": 0,
                "results": [
                    {"index": i, "state": "failed", "error": error}
                    for i in range(len(body["prompts"]))
                ],
            }
            return _ok({"handle": handle, "n": len(body["prompts"])}, 202)
        version = asked if self.pin_adapters else None
        if version is None:  # the newest adapter the sampler has, or the base model
            version = (
                self.trainer.get(s["model"] or "", {}).get("step", -1)
                if s["model"]
                else -1
            )
        results = []
        for i, p in enumerate(body["prompts"]):
            seqs = []
            budget = p.get("max_tokens") or 8
            if p.get("max_context_length") is not None:  # as the gateway does
                budget = min(budget, p["max_context_length"] - len(p["prompt_tokens"]))
            for _ in range(p.get("n", 1)):
                n = self._rng.randint(1, budget)
                seq = {
                    "tokens": [self._rng.randint(10, 1000) for _ in range(n)],
                    "stop_reason": self._rng.choice(["stop", "length"]),
                }
                if p.get("logprobs"):
                    seq["logprobs"] = [-0.5] * n
                seqs.append(seq)
            if self.fail_next_samples:
                error, retryable = self.fail_next_samples.pop(0)
                failed = {"index": i, "state": "failed", "error": error}
                if retryable is not None:
                    failed["retryable"] = retryable
                results.append(failed)
                continue
            results.append(
                {
                    "index": i,
                    "state": "done",
                    "sequences": seqs,
                    "policy_version": version,
                    "usage": {
                        "prompt_tokens": len(p["prompt_tokens"]),
                        "cached_tokens": min(
                            self.cached_tokens, len(p["prompt_tokens"])
                        ),
                        "completion_tokens": sum(len(x["tokens"]) for x in seqs),
                    },
                    **(
                        {
                            "prompt_logprobs": [None]
                            + [-0.25] * (len(p["prompt_tokens"]) - 1)
                        }
                        if p.get("prompt_logprobs")
                        else {}
                    ),
                }
            )
        if self.store_results:
            results = [self._stored(r) if r["state"] == "done" else r for r in results]
        self.jobs[handle] = {"polls": 0, "results": results}
        return _ok({"handle": handle, "n": len(body["prompts"])}, 202)

    def _stored(self, result):
        body = {k: v for k, v in result.items() if k not in ("index", "state")}
        data = gzip.compress(json.dumps(body).encode())
        key = f"sampling_results/{len(self.task_data)}.json.gz"
        self.task_data[key] = data
        return {
            "index": result["index"],
            "state": "done",
            "result_url": f"https://storage.test/{key}?sig=fake",
            "result_sha256": hashlib.sha256(data).hexdigest(),
            "result_bytes": len(data),
        }

    def release_samples(self) -> None:
        self.held_batches.clear()

    def _job_results(self, _body, handle):
        if self.poll_gate is not None:
            self.poll_gate.wait(10)
        if handle in self.held_batches:
            return _ok({"results": None})
        job = self.jobs.get(handle)
        if job is None:
            return _err(404, "batch not found")
        job["polls"] += 1
        if job["polls"] >= self.polls_until_done and self.results_gone_next:
            self.results_gone_next -= 1
            return _err(
                410, "this batch's results were already returned and have been released"
            )
        return _ok(
            {
                "results": job["results"]
                if job["polls"] >= self.polls_until_done
                else None
            }
        )

    def _store_adapter(self, path):
        import hashlib

        self.adapters[path] = _adapter_files(path)
        # The manifest's hashes are fixed at save time, as the trainer writes them.
        self.adapter_sha256[path] = {
            n: hashlib.sha256(b).hexdigest() for n, b in self.adapters[path].items()
        }

    def _owned_model(self, model_id):
        session = self._session(model_id.rsplit("-m", 1)[0])
        return session if session is not None and session["model"] == model_id else None

    def _one_checkpoint(self, _body, model_id, checkpoint_id):
        listed = json.loads(self._checkpoints(None, model_id).content)
        for item in listed.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                return _ok(item)
        return _err(404, "checkpoint not found")

    def _checkpoints(self, _body, model_id):
        if self._owned_model(model_id) is None:
            return _err(404, "model not found")
        prefix = f"mc://{model_id}/"
        items = [
            {
                "checkpoint_id": path[len(prefix) :],
                "checkpoint_type": "sampler",
                # Saved a minute apart, in the order they were saved.
                "time": f"2026-11-20T10:{n:02d}:00Z",
                "tinker_path": path,
                "size_bytes": sum(len(b) for b in files.values()),
                "expires_at": f"2026-11-27T10:{n:02d}:00Z",
            }
            for n, (path, files) in enumerate(self.adapters.items())
            if path.startswith(prefix)
        ]
        if self.lists_states:
            # After the adapters, in the order they were saved; `latest` newest.
            states = [p for p in self.states if p.startswith(prefix)]
            if model_id in self.trainer:
                states.append(f"{prefix}latest")
            items += [
                {
                    "checkpoint_id": path[len(prefix) :],
                    "checkpoint_type": "training",
                    "time": f"2026-11-20T11:{n:02d}:00Z",
                    "tinker_path": path,
                    "size_bytes": 1000,
                    "expires_at": None,
                }
                for n, path in enumerate(states)
            ]
        return _ok({"checkpoints": items, "cursor": None})

    def _download_urls(self, _body, model_id, checkpoint_id):
        path = f"mc://{model_id}/{checkpoint_id}"
        if self._owned_model(model_id) is None:
            return _err(404, "model not found")
        if path not in self.adapters:
            return _err(404, "checkpoint not found")
        key = path[len("mc://") :]
        files = self.adapters[path]
        return _ok(
            {
                "urls": {n: f"https://storage.test/{key}/{n}?sig=fake" for n in files},
                "expires": "2026-11-20T11:00:00Z",
                "sha256": self.adapter_sha256[path],
            }
        )

    def _start_upload(self, body):
        """As the gateway: the URL takes the file its header describes, once."""
        if body["base_model"] not in self.models:
            return _err(422, f"base model {body['base_model']} is not registered")
        header = json.loads(body["header"])
        upload_id = f"upl-{next(self._ids):024x}"
        size = (
            8 + len(body["header"]) + max(t["data_offsets"][1] for t in header.values())
        )
        self.uploads[upload_id] = {"body": body, "size": size, "file": None}
        return _ok(
            {
                "upload_id": upload_id,
                "url": f"https://storage.test/uploads/{upload_id}?sig=fake",
                "headers": {"Content-Length": str(size), "If-None-Match": "*"},
                "expires": "2026-12-29T11:00:00Z",
            },
            201,
        )

    def _finish_upload(self, body, upload_id):
        up = self.uploads.get(upload_id)
        if up is None:
            return _err(404, "upload not found")
        if up["file"] is None:
            return _err(409, "the file is not uploaded yet")
        up["finished"] = body == up["body"]
        return self._get_upload(None, upload_id)

    def _get_upload(self, _body, upload_id):
        up = self.uploads.get(upload_id)
        if up is None or not up.get("finished"):
            return _err(404, "upload not found")
        return _ok(
            {
                "path": f"mc://uploads/{upload_id}",
                "base_model": up["body"]["base_model"],
                "lora_rank": up["body"]["adapter_config"]["r"],
            }
        )

    def _put(self, request, key):
        up = self.uploads[key.removeprefix("uploads/")]
        status = self.fail_puts.pop(0) if self.fail_puts else 200
        if status not in (200, None):
            return httpx.Response(status)
        if up["file"] is not None:
            return httpx.Response(412)
        assert request.headers["if-none-match"] == "*"
        assert request.headers["content-length"] == str(up["size"])
        assert "transfer-encoding" not in request.headers  # storage takes no chunks
        up["file"] = request.read()
        assert len(up["file"]) == up["size"]
        if status is None:
            raise httpx.ReadError("reply lost", request=request)
        return httpx.Response(200)

    def _storage(self, request):
        self.storage_requests.append(request)
        key = request.url.path.lstrip("/")
        if request.method == "PUT":
            return self._put(request, key)
        if key in self.task_data and request.url.params.get("sig") == "fake":
            return httpx.Response(200, content=self.task_data[key])
        path, name = "mc://" + key.rsplit("/", 1)[0], key.rsplit("/", 1)[1]
        files = self.adapters.get(path, {})
        if name not in files or request.url.params.get("sig") != "fake":
            return httpx.Response(403, text="SignatureDoesNotMatch")
        return httpx.Response(200, content=files[name])

    def _queue(self, handle, result, held=False):
        self.jobs[handle] = {"polls": 0, "result": result, "held": held}


SAMPLE_PROMPT_FIELDS = {
    "prompt_tokens",
    "n",
    "logprobs",
    "max_tokens",
    "max_context_length",
    "images",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
    "stop_token_ids",
    "prompt_logprobs",  # iota-post-training#285
}


def _public(session):
    """A session as the gateway returns it: without the fake's own `model` key."""
    return {k: v for k, v in session.items() if k != "model"}


def _ok(body, status=200):
    return httpx.Response(status, json=body)


def _err(status, detail):
    return httpx.Response(status, json={"detail": detail})


def _adapter_files(path: str) -> Dict[str, bytes]:
    import hashlib

    return {
        "adapter_config.json": json.dumps(
            {"r": 32, "peft_type": "LORA", "for": path}
        ).encode(),
        "adapter_model.safetensors": hashlib.sha256(path.encode()).digest() * 64,
    }
