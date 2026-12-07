"""1-command client & coding-agent connector (`quasar connect <client>`).

Generates ready-to-paste configurations and launch commands for Claude Code, Cursor,
Cline, Open WebUI, OpenAI SDK, and Anthropic SDK — works seamlessly with both local
Quasar servers and authenticated Google Colab G4 Cloudflare/ngrok tunnels.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import urllib.request

CLIENT_CHOICES = (
    "claude-code",
    "cursor",
    "cline",
    "open-webui",
    "openai",
    "anthropic",
    "all",
)


def _probe_model_id(base_url: str, api_key: str | None) -> str | None:
    url = f"{base_url.rstrip('/')}/v1/models"
    hdrs = {}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
        hdrs["x-api-key"] = api_key
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
    except Exception:
        pass
    return None


def resolve_connection(url: str, model: str, api_key: str | None) -> tuple[str, str, str]:
    clean_url = url.rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3]
    key = api_key or os.environ.get("QUASAR_API_KEY") or "sk-quasar-local"
    if model and model != "auto":
        resolved_model = model
    else:
        resolved_model = _probe_model_id(clean_url, api_key) or "qwen4-35b-a3b"
    return clean_url, resolved_model, key


def render_connect_instructions(client: str, url: str, model: str, api_key: str) -> str:
    q_url = shlex.quote(url)
    q_v1 = shlex.quote(f"{url}/v1")
    q_key = shlex.quote(api_key)
    q_model = shlex.quote(model)

    if client == "claude-code":
        return (
            f"# Connect Claude Code directly to Quasar ({model})\n"
            f"export ANTHROPIC_BASE_URL={q_url}\n"
            f"export ANTHROPIC_AUTH_TOKEN={q_key}\n"
            f"export ANTHROPIC_MODEL={q_model}\n"
            f"export ANTHROPIC_SMALL_FAST_MODEL={q_model}\n"
            f"export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n"
            f"claude\n\n"
            f"# Or one-liner:\n"
            f"ANTHROPIC_BASE_URL={q_url} ANTHROPIC_AUTH_TOKEN={q_key} "
            f"ANTHROPIC_MODEL={q_model} ANTHROPIC_SMALL_FAST_MODEL={q_model} "
            f"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude\n"
        )

    if client == "cursor":
        return (
            f"# Connect Cursor to Quasar ({model})\n"
            f"1. Open Cursor Settings -> Models -> OpenAI API Key\n"
            f"2. Toggle 'Override OpenAI Base URL' ON:\n"
            f"     Base URL : {url}/v1\n"
            f"     API Key  : {api_key}\n"
            f"3. Add custom model ID:\n"
            f"     Model    : {model}\n"
        )

    if client == "cline":
        cfg = {
            "apiProvider": "openai",
            "openAiBaseUrl": f"{url}/v1",
            "openAiApiKey": api_key,
            "openAiModelId": model,
            "openAiModelInfo": {
                "maxTokens": 16384,
                "contextWindow": 524288 if "38" in model else 1048576,
                "supportsImages": True,
                "supportsPromptCache": True,
            },
        }
        return (
            f"# Connect Cline / Roo Code (VS Code) to Quasar ({model})\n"
            f"# Provider: OpenAI Compatible\n"
            + json.dumps(cfg, indent=2)
            + "\n"
        )

    if client == "open-webui":
        return (
            f"# Connect Open WebUI to Quasar ({model})\n"
            f"docker run -d --name open-webui -p 8080:8080 \\\n"
            f"  --add-host=host.docker.internal:host-gateway \\\n"
            f"  -e OPENAI_API_BASE_URL={q_v1} \\\n"
            f"  -e OPENAI_API_KEY={q_key} \\\n"
            f"  ghcr.io/open-webui/open-webui:main\n"
            f"# Then open http://localhost:8080\n"
        )

    if client == "openai":
        return (
            f"# Python OpenAI SDK -> Quasar ({model})\n"
            f"from openai import OpenAI\n\n"
            f"client = OpenAI(base_url={url + '/v1'!r}, api_key={api_key!r})\n"
            f"resp = client.chat.completions.create(\n"
            f"    model={model!r},\n"
            f"    messages=[{{'role': 'user', 'content': 'Explain SM120 FP4 tensor cores in 2 sentences.'}}],\n"
            f")\n"
            f"print(resp.choices[0].message.content)\n"
        )

    if client == "anthropic":
        return (
            f"# Python Anthropic SDK (with native thinking) -> Quasar ({model})\n"
            f"import anthropic\n\n"
            f"client = anthropic.Anthropic(base_url={url!r}, api_key={api_key!r})\n"
            f"msg = client.messages.create(\n"
            f"    model={model!r},\n"
            f"    max_tokens=1536,\n"
            f"    thinking={{'type': 'enabled', 'budget_tokens': 1024}},\n"
            f"    messages=[{{'role': 'user', 'content': 'Compute 18 * 25.'}}],\n"
            f")\n"
            f"print(msg.content)\n"
        )

    sections = []
    for c in ("claude-code", "cursor", "open-webui", "openai", "anthropic"):
        sections.append(f"=== {c} ===\n" + render_connect_instructions(c, url, model, api_key))
    return "\n".join(sections)


def run_connect(
    client: str,
    url: str = "http://127.0.0.1:30000",
    model: str = "auto",
    api_key: str | None = None,
    exec_client: bool = False,
) -> int:
    clean_url, resolved_model, key = resolve_connection(url, model, api_key)
    if exec_client:
        if client != "claude-code":
            raise SystemExit("ERROR: --exec is currently supported only for `quasar connect claude-code`.")
        claude_bin = shutil.which("claude")
        if not claude_bin:
            raise SystemExit("ERROR: `claude` CLI not found in PATH. Install Claude Code first or omit --exec.")
        env = dict(os.environ)
        env["ANTHROPIC_BASE_URL"] = clean_url
        env["ANTHROPIC_AUTH_TOKEN"] = key
        env["ANTHROPIC_MODEL"] = resolved_model
        env["ANTHROPIC_SMALL_FAST_MODEL"] = resolved_model
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        print(f"[quasar connect] Launching Claude Code -> {clean_url} (model={resolved_model})")
        return subprocess.call([claude_bin], env=env)

    print(render_connect_instructions(client, clean_url, resolved_model, key), end="")
    return 0
