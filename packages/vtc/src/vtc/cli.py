import argparse
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm


def main() -> None:
    """The `vtc` command line."""
    logger.remove()
    logger.add(lambda message: tqdm.write(message, end=''), colorize=True)
    parser = argparse.ArgumentParser(prog='vtc')
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='run the agent on a run config (resumable)')
    run.add_argument('config', type=Path, help='configs/runs/<id>.yaml')
    run.add_argument('--seed', type=int, required=True)
    run.add_argument('--max-tasks', type=int, required=True, help='cap on instances started')
    run.add_argument('--dry-run', action='store_true', help='print the plan and cost cap only')
    run.add_argument(
        '--allow-dirty', action='store_true', help='run on a dirty tree (exploratory)'
    )
    grade = commands.add_parser('grade', help='grade a run with the SWE-bench harness (resumable)')
    grade.add_argument('config', type=Path, help='configs/runs/<id>.yaml')
    grade.add_argument('--seed', type=int, required=True)
    grade.add_argument('--max-tasks', type=int, required=True, help='cap on instances graded')
    grade.add_argument('--dry-run', action='store_true', help='print the plan and cost cap only')
    grade.add_argument(
        '--allow-dirty', action='store_true', help='grade on a dirty tree (exploratory)'
    )
    check = commands.add_parser('check', help='integrity checks of a run (free, deterministic)')
    check.add_argument('config', type=Path, help='configs/runs/<id>.yaml')
    check.add_argument('--seed', type=int, required=True)
    check.add_argument(
        '--rebuild', action='store_true', help="also rebuild every call's prompt (CPU, minutes)"
    )
    judge = commands.add_parser('judge', help="an LLM judge's reading of a run's resolved tasks")
    judge.add_argument('config', type=Path, help='configs/runs/<id>.yaml')
    judge.add_argument('--seed', type=int, required=True)
    judge.add_argument('--judge', type=Path, required=True, help='configs/judges/<id>.yaml')
    judge.add_argument('--max-tasks', type=int, required=True, help='cap on instances judged')
    judge.add_argument('--dry-run', action='store_true', help='print the plan and cost only')
    judge.add_argument(
        '--allow-dirty', action='store_true', help='judge on a dirty tree (exploratory)'
    )
    evaluate = commands.add_parser(
        'eval', help='score one model in one command: serve it, run the tasks, grade (spends GPU)'
    )
    evaluate.add_argument(
        'config', type=Path, help='configs/runs/<id>.yaml with url TUNNEL_URL/...'
    )
    evaluate.add_argument('--server', type=Path, required=True, help='configs/servers/<id>.yaml')
    evaluate.add_argument('--seed', type=int, required=True)
    evaluate.add_argument('--max-tasks', type=int, required=True, help='cap on instances started')
    evaluate.add_argument(
        '--budget-minutes', type=float, default=120.0, help='whole command, server start included'
    )
    evaluate.add_argument(
        '--grade-reserve-minutes', type=float, default=10.0, help='kept for grading'
    )
    evaluate.add_argument('--dry-run', action='store_true', help='validate, print the plan only')
    evaluate.add_argument(
        '--allow-dirty', action='store_true', help='run on a dirty tree (exploratory)'
    )
    args = parser.parse_args()
    if args.command == 'eval':
        from vtc.agent.final_eval import (
            evaluate as evaluate_model,
        )  # imports Modal and the run path

        summary = evaluate_model(
            args.config, args.server, args.seed, args.max_tasks, args.budget_minutes,
            args.grade_reserve_minutes, args.allow_dirty, args.dry_run,
        )  # fmt: skip
        if summary is not None:
            print(summary.model_dump_json(indent=2))
        return
    if args.command == 'judge':
        from vtc.agent.judge import judge as judge_run

        judge_run(
            args.config, args.seed, args.judge, args.max_tasks, args.dry_run, args.allow_dirty
        )
        return
    if args.command == 'check':
        from vtc.agent.checks import check as check_run  # imports mini-swe-agent and Tinker

        check_run(args.config, args.seed, args.rebuild)
        return
    if args.command == 'grade':
        from vtc.agent.grade import grade as grade_run  # imports mini-swe-agent and swebench

        grade_run(args.config, args.seed, args.max_tasks, args.dry_run, args.allow_dirty)
        return
    if args.command == 'run':
        from vtc.agent.run import run as run_agent  # imports mini-swe-agent, Modal and Tinker

        run_agent(args.config, args.seed, args.max_tasks, args.dry_run, args.allow_dirty)
        return
    sys.exit(f'unknown command {args.command}')
