import pytest

from vtc.agent.final_eval import run_deadline_s, summarize, with_url
from vtc.agent.grade import GradeRecord
from vtc.agent.records import TaskRecord
from vtc.serving.modal_vllm import Adapter, vllm_command

CONFIG = """id: x
model_options:
  window: 8
  url: TUNNEL_URL/v1/chat/completions
model: m
"""


def _record(
    iid: str, calls: int, completion: int, peak: int, error: str | None = None
) -> TaskRecord:
    return TaskRecord.model_construct(
        instance_id=iid, model_calls=calls, completion_tokens=completion, peak_prompt_tokens=peak,
        peak_text_prompt_tokens=2 * peak, error=error,
    )  # fmt: skip


def _grade(iid: str, resolved: bool) -> GradeRecord:
    return GradeRecord.model_construct(instance_id=iid, resolved=resolved)


def test_with_url_fills_the_placeholder_and_keeps_the_rest() -> None:
    out = with_url(CONFIG, 'https://t.example/v1/chat/completions')
    url = '  url: https://t.example/v1/chat/completions\n'
    assert out == f'id: x\nmodel_options:\n  window: 8\n{url}model: m\n'


def test_with_url_refuses_a_config_without_the_placeholder() -> None:
    with pytest.raises(ValueError, match='TUNNEL_URL'):
        with_url(
            CONFIG.replace('TUNNEL_URL', 'https://fixed'), 'https://t.example/v1/chat/completions'
        )


def test_run_deadline_is_the_budget_minus_start_and_grading_reserve() -> None:
    assert run_deadline_s(120, 10, 15 * 60) == 95 * 60


def test_run_deadline_refuses_when_the_server_start_used_the_budget() -> None:
    with pytest.raises(TimeoutError):
        run_deadline_s(120, 10, 111 * 60)


def test_unfinished_and_errored_instances_count_as_unresolved() -> None:
    records = {'a': _record('a', 10, 1000, 8000), 'b': _record('b', 20, 3000, 12000),
               'c': _record('c', 5, 500, 4000, error='DaytonaBadGatewayError')}  # fmt: skip
    grades = {'a': _grade('a', True), 'b': _grade('b', False)}
    summary = summarize('r-s1', 'm', ['a', 'b', 'c', 'd'], records, grades, stopped=True)
    expected = dict(
        run_id='r-s1',
        model='m',
        instances=4,
        finished=2,
        resolved=1,
        resolved_rate=0.25,
        model_calls=30,
        completion_tokens=4000,
        mean_peak_prompt_tokens=10000.0,
        mean_peak_text_prompt_tokens=20000.0,
        stopped_at_deadline=True,
    )
    assert summary.model_dump() == expected


def test_the_base_server_runs_without_lora_and_the_adapter_server_with_it() -> None:
    base = vllm_command(None)
    adapter = vllm_command(Adapter(name='a1', volume_path='runs/e/engine/a1'))
    assert (
        '--enable-lora' in base,
        adapter[len(base):],
    ) == (False, ['--enable-lora', '--max-loras', '1', '--max-lora-rank', '16',
                  '--lora-modules', 'a1=/mnt/vtc/runs/e/engine/a1'])  # fmt: skip
