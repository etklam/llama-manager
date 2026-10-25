"""The Translation Preflight: the probe→clamp→plan decision before a run.

Two consumers used to hand-roll the same sequence — probe the server, abort
when it is unreachable, clamp the worker count to the server's slot count,
and explain either outcome — and the two copies drifted: the pipeline
re-clamped per file and deduplicated its note, the tab clamped once and had
no dedup at all. This module owns the whole flow so the probe, the clamp,
and the note formatting cannot drift apart again. Callers ask for one plan
per translation run and only present the result: the tab shows its
messagebox and log line, the pipeline its log line.

The HTTP probe stays in server_probe; preflight composes it. probe_server is
the substitutable seam — callers and tests patch it, not httpx.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from llm_target import MODE_REMOTE, MODE_OPENCODE, LLMTarget
from translation.server_probe import (
    ServerInfo,
    clamp_workers,
    probe_server,
    unreachable_message,
)


@dataclass(frozen=True)
class PreflightPlan:
    """What one preflight pass decided about a translation run.

    Well-formed for every probe outcome: an unreachable server still carries
    the requested worker count unchanged (there is no server to clamp
    against, and callers must not translate), and `note` is None exactly when
    there is nothing to tell the user.
    """

    reachable: bool
    workers: int
    info: ServerInfo
    note: Optional[str] = None


def run_preflight(api_url: str, requested_workers: int) -> PreflightPlan:
    """Probe the server and decide the workers for one translation run.

    Never raises: probe_server already turns transport failures into data,
    and every outcome becomes a plan. The note — the unreachable message or
    the clamp explanation — is formatted here, once, so every consumer
    presents the same user-facing text.
    """
    info = probe_server(api_url)
    if not info.reachable:
        return PreflightPlan(
            reachable=False,
            workers=requested_workers,
            info=info,
            note=unreachable_message(api_url, info),
        )

    workers, clamp_note = clamp_workers(requested_workers, info)
    return PreflightPlan(
        reachable=True,
        workers=workers,
        info=info,
        note=clamp_note,
    )


def plan_for_target(target: LLMTarget, requested_workers: int) -> PreflightPlan:
    """Decide the preflight plan for whichever backend `target` names.

    This is the one place the backend split reaches the preflight: local keeps
    the whole /props probe→clamp→cold-start-tolerant flow above, while remote
    never calls llama-server /props, never clamps workers to llama-server
    slots, and never polls for a model load — a remote API is either
    configured or it is not, and connection failures belong to the
    OpenAI-compatible client, not to a probe guessing at llama.cpp semantics.
    """
    if target.mode == MODE_OPENCODE:
        return _plan_opencode(target, requested_workers)
    if target.mode == MODE_REMOTE:
        return _plan_remote(target, requested_workers)
    return run_preflight(target.api_url, requested_workers)


def _plan_remote(target: LLMTarget, requested_workers: int) -> PreflightPlan:
    """Validate a remote target's configuration, with the profile named.

    No network call: /models and /props semantics differ per provider, so a
    probe would reject valid endpoints. Instead the plan reports what is
    knowable locally — profile, base URL, model, and whether a credential was
    found — and leaves live failures to the client, which reports them with
    the endpoint attached.
    """
    problems = []
    if not target.api_url:
        problems.append("base URL is empty")
    if not target.model:
        problems.append("model is empty")
    if target.key_env and not target.api_key:
        problems.append(
            f"API key not found (enter a session key or set {target.key_env})"
        )

    if problems:
        detail = "; ".join(problems)
        return PreflightPlan(
            reachable=False,
            workers=requested_workers,
            info=ServerInfo(reachable=False, error=detail),
            note=f"遠端 LLM 設定不完整 ({target.name}): {detail}",
        )

    return PreflightPlan(
        reachable=True,
        workers=requested_workers,
        info=ServerInfo(reachable=True),
    )



def _plan_opencode(target: LLMTarget, requested_workers: int) -> PreflightPlan:
    from translation.opencode_session import inspect_cli
    try:
        version = inspect_cli(target)
        return PreflightPlan(True, 1, ServerInfo(reachable=True),
                             note=f'{version}：每個檔案一個 CLI session，讀檔、翻譯及寫出候選結果。')
    except Exception as error:
        detail = str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__
        return PreflightPlan(False, 1, ServerInfo(reachable=False, error=detail),
                             note=f'OpenCode CLI 檢查失敗：{detail}')
