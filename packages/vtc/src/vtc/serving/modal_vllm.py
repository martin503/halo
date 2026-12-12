import os
import subprocess
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import modal
from pydantic import BaseModel, ConfigDict

# Halo 1.3.1's vLLM rollout image: the only one serving Inkling 2 with expert LoRA (SM100/SM103).
IMAGE_TAG = 'public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1'
MODEL = 'thinkingmachines/Inkling-2-Mini'
REVISION = 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
VOLUME = 'vtc-halo'
VOLUME_PATH = '/mnt/vtc'
PORT = 8000
# The eval's context cap is 95,000 tokens (prompt + reply); a little room above it.
MAX_MODEL_LEN = 98304
STARTUP_S = 30 * 60
TIMEOUT_S = 4 * 60 * 60
WARMUP_REQUESTS = 4
URLS = 'vtc-eval-urls'

app = modal.App('vtc-eval-server')
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .add_local_file(
        Path(__file__).with_name('vllm_situ_fix.py'), '/exp/vllm_situ_fix.py', copy=True
    )
    .run_commands('python3 /exp/vllm_situ_fix.py')
    .env({'HF_HOME': f'{VOLUME_PATH}/hf', 'HF_HUB_OFFLINE': '1'})
)


class Adapter(BaseModel):
    """A LoRA adapter for vLLM: the name requests use and its directory on the Modal volume."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    volume_path: str  # relative to the volume root, e.g. runs/<experiment>/engine/<name>


class ServerConfig(BaseModel):
    """An eval server (configs/servers/<id>.yaml): GPU, host, and the adapter served beside the
    base model."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    gpu: str
    cpu: int
    memory_gib: int
    adapter: Adapter | None  # None: the base model only, no LoRA


@app.function(
    image=image, gpu='B300', cpu=16, memory=64 * 1024,
    volumes={VOLUME_PATH: modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)},
    secrets=[modal.Secret.from_name('vllm-eval')], timeout=TIMEOUT_S,
)  # fmt: skip
def serve(adapter: dict | None, key: str) -> None:
    """Start vLLM, wait until healthy, warm it up with image requests through localhost (a cold
    server's first calls took about 470 s), then open a Modal tunnel (no web-endpoint 150 s limit,
    no redirects) and publish its URL under `key` in the Dict URLS. Runs until vLLM exits or the
    app stops."""
    import httpx

    if not os.environ.get('VLLM_API_KEY'):
        raise RuntimeError('the vllm-eval secret sets no VLLM_API_KEY')
    served = Adapter.model_validate(adapter) if adapter else None
    proc = subprocess.Popen(vllm_command(served))
    base = f'http://127.0.0.1:{PORT}'
    deadline = time.monotonic() + STARTUP_S
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM exited during startup with code {proc.returncode}')
        if time.monotonic() > deadline:
            raise TimeoutError(f'vLLM not healthy after {STARTUP_S} s')
        try:
            if httpx.get(f'{base}/health', timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(5)
    warm_up(base, served.name if served else MODEL)
    with modal.forward(PORT) as tunnel:
        modal.Dict.from_name(URLS, create_if_missing=True)[key] = tunnel.url
        print(
            f'[server] warm, serving {served.name if served else MODEL} at {tunnel.url}',
            flush=True,
        )
        while proc.poll() is None:
            time.sleep(10)
    raise RuntimeError(f'vLLM exited with code {proc.returncode}')


def vllm_command(adapter: Adapter | None) -> list[str]:
    """The `vllm serve` command: the base model, plus the adapter's LoRA when given. vLLM reads
    its API key from VLLM_API_KEY; --api-key would print it with the startup args."""
    cmd = [
        'vllm', 'serve', MODEL, '--revision', REVISION, '--host', '0.0.0.0',
        '--port', str(PORT), '--quantization', 'inkling2', '--max-model-len', str(MAX_MODEL_LEN),
        '--gpu-memory-utilization', '0.9', '--enable-auto-tool-choice',
        '--tool-call-parser', 'inkling', '--reasoning-parser', 'inkling',
        '--enable-prefix-caching',
    ]  # fmt: skip
    if adapter is None:
        return cmd
    return [*cmd, '--enable-lora', '--max-loras', '1', '--max-lora-rank', '16',
            '--lora-modules', f'{adapter.name}={VOLUME_PATH}/{adapter.volume_path}']  # fmt: skip


def warm_up(base: str, model: str) -> None:
    """WARMUP_REQUESTS concurrent chat requests to `model`, each with a rendered page image."""
    import base64
    import io
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from PIL import Image, ImageDraw

    page = Image.new('RGB', (1200, 800), 'white')
    ImageDraw.Draw(page).text((20, 20), 'def warm_up():\n    return 42\n' * 20, fill='black')
    buffer = io.BytesIO()
    page.save(buffer, format='PNG')
    data = base64.b64encode(buffer.getvalue()).decode()
    body = {
        'model': model, 'max_tokens': 32, 'temperature': 0.0,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'What does the function on this page return? One word.'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{data}'}},
        ]}],
    }  # fmt: skip
    headers = {'Authorization': f'Bearer {os.environ["VLLM_API_KEY"]}'}

    def one(_: int) -> None:
        response = httpx.post(
            f'{base}/v1/chat/completions', json=body, headers=headers, timeout=1200
        )
        if response.status_code != 200:
            raise RuntimeError(f'warm-up HTTP {response.status_code}: {response.text[:500]}')

    with ThreadPoolExecutor(WARMUP_REQUESTS) as pool:
        list(pool.map(one, range(WARMUP_REQUESTS)))


@contextmanager
def running_server(config: ServerConfig, poll_s: float = 15) -> Generator[str]:
    """Yield the chat-completions URL of a warm server for `config`; the server stops when the
    block exits (an ephemeral app: nothing keeps running, or billing, after the command ends or
    fails)."""
    key = uuid.uuid4().hex
    urls = modal.Dict.from_name(URLS, create_if_missing=True)
    function = serve.with_options(gpu=config.gpu, cpu=config.cpu, memory=config.memory_gib * 1024)
    with modal.enable_output(), app.run():
        call = function.spawn(config.adapter.model_dump() if config.adapter else None, key)
        deadline = time.monotonic() + STARTUP_S + 600
        while (url := urls.get(key)) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f'the server published no URL within {STARTUP_S + 600} s')
            try:
                call.get(timeout=0)  # raises if the server function already failed
            except TimeoutError:
                pass
            time.sleep(poll_s)
        yield f'{url}/v1/chat/completions'
