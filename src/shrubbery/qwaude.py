#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["typer>=0.19", "huggingface_hub>=0.25"]
# ///
# Sized for one machine instead of probing it:
#   GPU  NVIDIA GeForce RTX 3090 Ti, 24 GiB VRAM (about 1.8 GiB taken by the display)
#   RAM  96 GiB, of which 10 GiB is always busy; no swap file
#   CPU  AMD Ryzen 9 7950X, 16 cores / 32 threads
#
# Adding a preset (notes for the coding agent):
#   1. Quant: a dense model must sit wholly in VRAM: file + draft file + KV cache
#      (ctx x KV bytes per token) + compute buffers under ~20.5 GiB. An MoE model
#      may spill to RAM: file under ~100 GiB. Take the largest quant that fits,
#      except that with moe_cache_fit the non-expert weights compete with the
#      expert cache for VRAM: nemochonk ran 46 tok/s with them in Q8_0, 33 in BF16.
#      Set moe_cache_fit on an MoE model that spills: it caches the most used
#      experts in VRAM (qwen4 went from 50 to 91 tok/s, flash from 26 to 46).
#      When the cache holds little, moe_cache_cpu_share=0.5 lets the CPU compute
#      half of the misses (nemochonk at 1M: 52 to 64 tok/s; no gain with a big cache).
#   2. Verify on the GPU: serve it and time generation. --fit pushes layers to the
#      CPU silently, which shows as a sharp drop in tokens/s (27b: 87 tok/s at 64K
#      context, 53 at 72K). Set ctx to the largest value before the drop, at most the
#      model's context_length (GGUF metadata); go one quant down if it is too small.
#   3. MTP: if the model has an MTP head (in the file or a separate draft), set
#      spec=MTP and compare against no drafting on real prompts, reading
#      predicted_per_second and draft_n_accepted from the llama-server response
#      timings. llama bench cannot draft. 2 drafted tokens beat 3 on bonsai and 27b.
#      On an MoE model with moe_cache_fit the draft also shrinks the expert cache:
#      nemochonk ran 65 tok/s without MTP and 46 with it.
#   4. Threads and micro-batch matter only when layers run on the CPU: sweep them with
#      llama bench -m <gguf> -fa on -t 8,16,24,32 (or -ub 512,1024,2048) and
#      hard-code the winner in server_command.

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from huggingface_hub import snapshot_download

app = typer.Typer(add_completion=False)

HOST = "127.0.0.1"
PORT = 8080
UBATCH = 1024
MAX_OUTPUT_TOKENS = 32768
FIT_TARGET_MIB = 1536

QWEN_SAMPLING = ("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0")
MISTRAL_SAMPLING = (
    "--temp",
    "1.0",
    "--top-p",
    "1.0",
    "--top-k",
    "0",
    "--min-p",
    "0.005",
)


@dataclass(frozen=True)
class Preset:
    repo: str
    files: str
    ctx: int
    sampling: tuple[str, ...]
    reasoning_effort: str
    spec: tuple[str, ...] = ()
    draft: Optional[str] = None
    draft_repo: Optional[str] = None
    kv_cache: str = "f16"
    moe_cache_fit: bool = False
    moe_cache_cpu_share: float = 0.0

    @property
    def draft_source(self) -> str:
        return self.draft_repo or self.repo

    @property
    def output_tokens(self) -> int:
        return min(MAX_OUTPUT_TOKENS, self.ctx // 4)

    @property
    def reasoning_budget(self) -> int:
        return self.output_tokens // 2


MTP = (
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-min",
    "0",
    "--spec-draft-n-max",
    "2",
    "--spec-draft-p-min",
    "0",
)


DEFAULT_MODEL = "qwen4"  # qwen4 leads for coding, flash for finance

STOCK_PRESETS: dict[str, Preset] = {
    "bonsai": Preset(
        # DeepSWE 27.0, SWE-bench Verified 75.6, 103 tok/s
        repo="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        files="Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        kv_cache="q8_0",
    ),
    "flash": Preset(
        # DeepSWE 58.7, SWE-bench Pro 62.5,
        # APEX-Agents 61.0, AA-Briefcase Elo 1567, CoWorkBench 73.9, 53 tok/s
        repo="unsloth/Qwen3.8-Flash-Next-GGUF",
        files="UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-*.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        kv_cache="q8_0",
        moe_cache_fit=True,
    ),
    "27b": Preset(
        # DeepSWE 42.2, SWE-bench Pro 61.7,
        # APEX-Agents 47.5, AA-Briefcase Elo 1391, CoWorkBench 70.7, 91 tok/s
        repo="unsloth/Qwen3.8-27B-GGUF",
        files="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        ctx=65536,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        draft="MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
        kv_cache="q8_0",
    ),
    "qwen4": Preset(
        # DeepSWE 61.8, APEX-Agents 59.0,
        # AA-Briefcase Elo 1486, 106 tok/s
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        files="Q8_0/Qwen4-35B-A3B-Q8_0-*.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        kv_cache="q8_0",
        moe_cache_fit=True,
    ),
    "nemochonk": Preset(
        # AA Intelligence Index 35.7, Terminal-Bench 4.1 32.8,
        # FrontierCode 2.0-AA 28.2, AA-Briefcase v1.1 54.6, 64 tok/s
        repo="ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        files="NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        ctx=1048576,
        sampling=MISTRAL_SAMPLING,
        reasoning_effort="max",
        kv_cache="q8_0",
        moe_cache_fit=True,
        moe_cache_cpu_share=0.5,
    ),
}

ABLITERATED_PRESETS: dict[str, Preset] = {
    "bonsai": Preset(
        repo="onemunanoyo/Ternary-Bonsai-2.5-27B-Abliterated-GGUF",
        files="Ternary-Bonsai-2.5-27B-Abliterated-Q2_0-mtp.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        kv_cache="q8_0",
    ),
    "flash": Preset(
        repo="huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF",
        files="unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-*.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        kv_cache="q8_0",
        moe_cache_fit=True,
    ),
    "27b": Preset(
        repo="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        files="Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf",
        ctx=65536,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        draft="MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
        draft_repo="unsloth/Qwen3.8-27B-GGUF",
        kv_cache="q8_0",
    ),
    "qwen4": Preset(
        repo="huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
        files="unsloth/Q8_0/Qwen4-35B-A3B-Q8_0-*.gguf",
        ctx=262144,
        sampling=QWEN_SAMPLING,
        reasoning_effort="xhigh",
        spec=MTP,
        kv_cache="q8_0",
        moe_cache_fit=True,
    ),
    "nemochonk": Preset(
        repo="onemunanoyo/NemoChonk-Nano-95B-A7B-Preview-Abliterated-GGUF",
        files="NemoChonk-Nano-95B-A7B-Preview-Abliterated-MXFP4_MOE/"
        "NemoChonk-Nano-95B-A7B-Preview-Abliterated-MXFP4_MOE-*.gguf",
        ctx=1048576,
        sampling=MISTRAL_SAMPLING,
        reasoning_effort="max",
        kv_cache="q8_0",
        moe_cache_fit=True,
        moe_cache_cpu_share=0.5,
    ),
}

PRESETS = ABLITERATED_PRESETS if os.environ.get("ABLITERATED") else STOCK_PRESETS

MODEL_HELP = "; ".join(f"{name}: {p.repo}" for name, p in PRESETS.items())


class Agent(str, Enum):
    opencode = "opencode"
    claude = "claude"
    hermes = "hermes"


def root() -> Path:
    path = Path(os.environ.get("LLM_ROOT", Path.home() / "llm")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def preset_or_die(name: str) -> Preset:
    if name not in PRESETS:
        raise typer.BadParameter(
            f"unknown model '{name}', choose from: {', '.join(PRESETS)}"
        )
    return PRESETS[name]


def fetch(repo_id: str, pattern: str) -> Path:
    return Path(snapshot_download(repo_id=repo_id, allow_patterns=[pattern]))


def shards(p: Preset) -> list[Path]:
    return sorted(fetch(p.repo, p.files).glob(p.files))


def first_shard(p: Preset) -> Path:
    files = shards(p)
    if not files:
        typer.echo(
            f"No {p.files} in {p.repo}",
            err=True,
        )
        raise typer.Exit(1)
    return files[0]


def draft_path(p: Preset, draft: str) -> Path:
    return fetch(p.draft_source, draft) / draft


def draft_args(p: Preset) -> list[str]:
    if p.draft is None:
        return list(p.spec)
    return ["-md", str(draft_path(p, p.draft)), *p.spec]


def moe_cache_args(p: Preset) -> list[str]:
    if not p.moe_cache_fit:
        return []
    if not p.moe_cache_cpu_share:
        return ["--moe-cache-fit"]
    return ["--moe-cache-fit", "--moe-cache-cpu-share", str(p.moe_cache_cpu_share)]


def llama_server() -> list[str]:
    b = shutil.which("llama-server")
    if b is None:
        typer.echo(
            "Missing llama-server on PATH: the Dockerfile installs llama.cpp",
            err=True,
        )
        raise typer.Exit(1)
    return [b]


_GGUF_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def gguf_meta(path: Path) -> dict[str, str | int | float | bool]:
    """Read scalar/string KV metadata from a GGUF header (arrays are skipped)."""
    out: dict[str, str | int | float | bool] = {}
    with path.open("rb") as f:

        def read(fmt: str):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def read_str() -> str:
            return f.read(read("<Q")).decode("utf-8", "replace")

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        if read("<I") < 2:
            raise ValueError("GGUF v1 not supported")
        read("<Q")  # tensor count
        for _ in range(read("<Q")):
            key, typ = read_str(), read("<I")
            if typ == 8:
                out[key] = read_str()
            elif typ == 9:
                atyp, n = read("<I"), read("<Q")
                if atyp == 8:
                    for _ in range(n):
                        f.seek(read("<Q"), 1)
                else:
                    f.seek(n * struct.calcsize(_GGUF_SCALAR[atyp]), 1)
            else:
                out[key] = read(_GGUF_SCALAR[typ])
    return out


def server_command(p: Preset, model: str, gguf: Path, template: list[str]) -> list[str]:
    return [
        *llama_server(),
        "-m",
        str(gguf),
        "--alias",
        model,
        "--jinja",
        "-c",
        str(p.ctx),
        "-fa",
        "on",
        "-b",
        str(UBATCH),
        "-ub",
        str(UBATCH),
        "--host",
        HOST,
        "--port",
        str(PORT),
        "-np",
        "1",
        "--fit",
        "on",
        "--fit-target",
        str(FIT_TARGET_MIB),
        "-ctk",
        p.kv_cache,
        "-ctv",
        p.kv_cache,
        *p.sampling,
        "--reasoning-effort",
        p.reasoning_effort,
        "--reasoning-budget",
        str(p.reasoning_budget),
        *draft_args(p),
        *moe_cache_args(p),
        "-lm",
        "mlock",
        *template,
    ]


def ensure_opencode_config(model: str, base_url: str) -> None:
    config_path = Path("~/.config/opencode/opencode.json").expanduser()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    models = {
        name: {
            "name": name,
            "tool_call": True,
            "attachment": True,
            "reasoning": True,
            "limit": {"context": p.ctx, "output": p.output_tokens},
        }
        for name, p in PRESETS.items()
    }
    config = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "llama.cpp",
                "options": {"baseURL": f"{base_url}/v1"},
                "models": models,
            },
        },
        "model": f"llama.cpp/{model}",
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def hermes_config_set(key: str, value: object) -> None:
    subprocess.run(
        ["hermes", "config", "set", key, json.dumps(value)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def ensure_hermes_config() -> None:
    hermes_config_set("updates.check", False)
    hermes_config_set(
        "telemetry.shared_metrics",
        {"enabled": False, "send": False, "offer_version": 2},
    )


def ensure_attribution_header_disabled() -> None:
    settings_path = Path("~/.claude/settings.json").expanduser()
    settings = {}
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    settings.setdefault("env", {}).update({"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"})
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")


SYSTEM_MESSAGE_RAISE = (
    "{{- raise_exception('System message must be at the beginning.') }}"
)
SYSTEM_MESSAGE_TURN = "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}"


def mid_conversation_system_template(gguf: Path, destination: Path) -> list[str]:
    template = str(gguf_meta(gguf).get("tokenizer.chat_template", ""))
    if SYSTEM_MESSAGE_RAISE not in template:
        return []
    destination.write_text(template.replace(SYSTEM_MESSAGE_RAISE, SYSTEM_MESSAGE_TURN))
    return ["--chat-template-file", str(destination)]


def wait_until_healthy(
    process: subprocess.Popen, base_url: str, log_path: Path
) -> None:
    while process.poll() is None:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    typer.echo(
        f"llama-server exited with {process.returncode}, see {log_path}",
        err=True,
    )
    raise typer.Exit(1)


def agent_command(
    agent: Agent, model: str, base_url: str, extra: list[str]
) -> list[str]:
    match agent:
        case Agent.opencode:
            ensure_opencode_config(model, base_url)
            return ["opencode", *extra]
        case Agent.claude:
            ensure_attribution_header_disabled()
            os.environ["ANTHROPIC_AUTH_TOKEN"] = "llama.cpp"
            os.environ["ANTHROPIC_BASE_URL"] = base_url
            return ["claude", "--model", model, *extra]
        case Agent.hermes:
            ensure_hermes_config()
            return [
                "hermes",
                "chat",
                "--provider",
                "custom",
                "--base-url",
                f"{base_url}/v1",
                "--api-key",
                "llama.cpp",
                "-m",
                model,
                *extra,
            ]


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def main(
    ctx: typer.Context,
    model: Annotated[str, typer.Option(help=MODEL_HELP)] = DEFAULT_MODEL,
    agent: Annotated[
        Agent, typer.Option(help="coding agent to run against the server")
    ] = Agent.opencode,
) -> None:
    p = preset_or_die(model)

    base_url = f"http://{HOST}:{PORT}"
    log_path = root() / f"llama-server.{model}.log"
    gguf = first_shard(p)
    template = mid_conversation_system_template(gguf, root() / f"{model}.jinja")
    args = server_command(p, model, gguf, template)
    typer.secho("+ " + " ".join(args) + f" > {log_path}", fg="cyan", err=True)
    with (
        log_path.open("w") as log,
        subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT) as server,
    ):
        try:
            wait_until_healthy(server, base_url, log_path)
            subprocess.run(agent_command(agent, model, base_url, ctx.args), check=False)
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    app()
