import os
import subprocess
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import modal
from pydantic import BaseModel, ConfigDict, model_validator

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
# source: hub. Base weights and adapter come from the Hugging Face Hub into this volume, created on
# first use, so the eval runs in any Modal account; the first start also downloads the base model.
HUB_VOLUME = 'vtc-eval-hub'
HUB_PATH = '/mnt/hub'
HUB_DOWNLOAD_S = 30 * 60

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
# Its own app, so that starting it never looks up the vtc-halo volume (absent outside our account).
hub_app = modal.App('vtc-eval-server-hub')
hub_image = image.env({'HF_HOME': f'{HUB_PATH}/hf', 'HF_HUB_OFFLINE': '0'})
hub_volume = modal.Volume.from_name(HUB_VOLUME, create_if_missing=True, version=2)


class Adapter(BaseModel):
    """A LoRA adapter for vLLM: the name requests use, and where it is: a directory on the vtc-halo
    volume, or a Hugging Face repo at a pinned revision (and subfolder)."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    volume_path: str | None = (
        None  # relative to the volume root, e.g. runs/<experiment>/engine/<name>
    )
    hub_repo: str | None = None
    hub_revision: str | None = None  # a commit sha, so a rerun serves the same weights
    hub_subfolder: str = ''

    @model_validator(mode='after')
    def _one_location(self) -> 'Adapter':
        if (self.volume_path is None) == (self.hub_repo is None):
            raise ValueError(f'adapter {self.name}: give exactly one of volume_path or hub_repo')
        if self.hub_repo is not None and not self.hub_revision:
            raise ValueError(f'adapter {self.name}: hub_repo needs a hub_revision')
        return self


class ServerConfig(BaseModel):
    """An eval server (configs/servers/<id>.yaml): GPU, host, and the adapter served beside the
    base model."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    gpu: str
    cpu: int
    memory_gib: int
    adapter: Adapter | None  # None: the base model only, no LoRA
    # volume: weights from our vtc-halo volume; hub: from the Hugging Face Hub (any Modal account).
    source: Literal['volume', 'hub'] = 'volume'

    @model_validator(mode='after')
    def _adapter_matches_source(self) -> 'ServerConfig':
        if self.adapter is None:
            return self
        if self.source == 'hub' and self.adapter.hub_repo is None:
            raise ValueError(f'{self.id}: source hub needs the adapter as hub_repo')
        if self.source == 'volume' and self.adapter.volume_path is None:
            raise ValueError(f'{self.id}: source volume needs the adapter as volume_path')
        return self


@app.function(
    image=image, gpu='B300', cpu=16, memory=64 * 1024,
    volumes={VOLUME_PATH: modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)},
    secrets=[modal.Secret.from_name('vllm-eval')], timeout=TIMEOUT_S,
)  # fmt: skip
def serve(adapter: dict | None, key: str) -> None:
    """`serve_weights` with the base model and adapter from the vtc-halo volume."""
    served = Adapter.model_validate(adapter) if adapter else None
    serve_weights(served, None, key)


@hub_app.function(
    image=hub_image, gpu='B300', cpu=16, memory=64 * 1024,
    volumes={HUB_PATH: hub_volume},
    secrets=[modal.Secret.from_name('vllm-eval')], timeout=TIMEOUT_S,
)  # fmt: skip
def serve_hub(adapter: dict | None, key: str) -> None:
    """`serve_weights` with the base model and adapter downloaded from the Hub into HUB_VOLUME
    (kept for the next start)."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION)
    served = Adapter.model_validate(adapter) if adapter else None
    adapter_dir = None
    if served is not None:
        assert served.hub_repo is not None, 'ServerConfig checks that a hub source names a repo'
        patterns = [f'{served.hub_subfolder}/*'] if served.hub_subfolder else None
        local = snapshot_download(
            served.hub_repo, revision=served.hub_revision, allow_patterns=patterns
        )
        adapter_dir = str(Path(local) / served.hub_subfolder)
    hub_volume.commit()
    serve_weights(served, adapter_dir, key)


def serve_weights(served: Adapter | None, adapter_dir: str | None, key: str) -> None:
    """Start vLLM, wait until healthy, warm it up with image requests through localhost (a cold
    server's first calls took about 470 s), then open a Modal tunnel (no web-endpoint 150 s limit,
    no redirects) and publish its URL under `key` in the Dict URLS. Runs until vLLM exits or the
    app stops."""
    import httpx

    if not os.environ.get('VLLM_API_KEY'):
        raise RuntimeError('the vllm-eval secret sets no VLLM_API_KEY')
    proc = subprocess.Popen(vllm_command(served, adapter_dir))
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


def vllm_command(adapter: Adapter | None, adapter_dir: str | None = None) -> list[str]:
    """The `vllm serve` command: the base model, plus the adapter's LoRA when given, from
    `adapter_dir` (default: its directory on the volume). vLLM reads its API key from VLLM_API_KEY;
    --api-key would print it with the startup args."""
    cmd = [
        'vllm', 'serve', MODEL, '--revision', REVISION, '--host', '0.0.0.0',
        '--port', str(PORT), '--quantization', 'inkling2', '--max-model-len', str(MAX_MODEL_LEN),
        '--gpu-memory-utilization', '0.9', '--enable-auto-tool-choice',
        '--tool-call-parser', 'inkling', '--reasoning-parser', 'inkling',
        '--enable-prefix-caching',
    ]  # fmt: skip
    if adapter is None:
        return cmd
    path = adapter_dir or f'{VOLUME_PATH}/{adapter.volume_path}'
    return [*cmd, '--enable-lora', '--max-loras', '1', '--max-lora-rank', '16',
            '--lora-modules', f'{adapter.name}={path}']  # fmt: skip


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
    hub = config.source == 'hub'
    function = (serve_hub if hub else serve).with_options(
        gpu=config.gpu, cpu=config.cpu, memory=config.memory_gib * 1024
    )
    limit_s = STARTUP_S + 600 + (HUB_DOWNLOAD_S if hub else 0)
    with modal.enable_output(), (hub_app if hub else app).run():
        call = function.spawn(config.adapter.model_dump() if config.adapter else None, key)
        deadline = time.monotonic() + limit_s
        while (url := urls.get(key)) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f'the server published no URL within {limit_s} s')
            try:
                call.get(timeout=0)  # raises if the server function already failed
            except TimeoutError:
                pass
            time.sleep(poll_s)
        yield f'{url}/v1/chat/completions'
