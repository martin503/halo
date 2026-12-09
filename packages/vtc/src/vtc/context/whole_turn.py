import hashlib
import json
import re
from typing import Any, Literal

from vtc.render.layouts.stitch import Grid, Section, page_text, render_sections
from vtc.render.tokens import count_text_tokens, image_cost

# Whole-turn packing under a block schedule (PLAN.md decision log, 2026-12-09): the system prompt
# and the issue stay text; an old turn (reasoning, message, commands, outputs) becomes one user
# message of stitch pages, or of the exact text those pages draw; old turns are packed W - 1 at a
# time, so 1 to W - 1 recent turns stay as normal messages and the packed prefix is fixed for
# W - 1 calls (one SFT row per block).

type Message = dict[str, Any]
type PackAs = Literal['images', 'text']

OUTPUT_BLOCK = re.compile(r'<(output|output_head|output_tail)>\n(.*?)</\1>', re.DOTALL)
RETURNCODE = re.compile(r'<returncode>(-?\d+)</returncode>\n?')

_TURNS = (
    'Earlier turns of this conversation (your reasoning, messages, commands and their outputs) '
    'are shown {shown}, one turn per message; the most recent turns stay as normal messages, '
    'between 1 and {last} of them: whenever {window} turns are normal messages, the oldest {last} '
    '{become}. Each turn is divided into sections, each starting with {header}; the first one '
    'also names the turn, such as TURN 4 · REASONING. The sections are REASONING (your '
    'reasoning), MESSAGE (your message), BASH CALL (a command you ran), OUTPUT (exit N) (its '
    'output and exit code), OUTPUT START and OUTPUT END (the beginning and the end of an output '
    'too long to show whole), NOTE (a note about that output), ENVIRONMENT (a message from the '
    'environment). A section may be empty.\n'
)
_LINES = (
    '- Each line starts with a marker `[N:K]`{marker}. N is the line number within its section, '
    'counted from 1, K is how many spaces the line is indented by, and the text after the marker '
    'is the line without that indentation. A blank line is just its marker.\n'
    '- Lines follow each other without line breaks: each marker after the first stands for one '
    'line break. {rows}'
)
_ESCAPES = (
    '- Characters that cannot be {verb} {how} Python escape sequences{where}, for example `\\t` '
    'for a tab, `\\r` for a carriage return, `\\x1b` for the escape character and `\\u30fc` for '
    '`ー`: each {unit}stands for exactly one character.'
)
_REUSE = (
    'What those {packed} show is complete and accurate, the same as when you first saw it: rely '
    'on it instead of looking again. Do not re-run a command or re-read a file to see something '
    'an earlier turn already shows; read a file again only to copy the exact lines you are about '
    'to edit.'
)
OFFLINE_NOTE = (
    'This environment has no internet access. Commands that download or fetch anything (pip '
    'install or download, curl, wget, git clone or fetch, GitHub, PyPI) will fail. Work only with '
    'the repository and the packages already installed.'
)


def system_note(window: int, pack_as: PackAs) -> str:
    """What the system prompt adds: how old turns are packed and how to read them."""
    last = window - 1
    if pack_as == 'images':
        turns = _TURNS.format(
            shown='as images in user messages', last=last, window=window,
            become='become images together',
            header='a header in white on dark gray that always starts a new row',
        )  # fmt: skip
        lines = _LINES.format(
            marker=' drawn in blue (only blue brackets form markers; black brackets are part of '
            'the text)',
            rows='When a row ends and the next row does not start with a marker, the text simply '
            'continues: join the two rows directly, adding nothing. When a row ends early, the '
            'rest of it is filled with a red block: nothing is missing there, the text continues '
            'at the start of the next row.\n',
        )
        escapes = _ESCAPES.format(
            verb='drawn', how='are shown as', where=' in purple on a light purple background',
            unit='purple unit ',
        ) + ' A black backslash is an ordinary backslash.'  # fmt: skip
        layout = (
            '\n- The image has columns separated by thin vertical lines. Read a column top to '
            'bottom, then the next column. A text too long for one image continues in the next '
            'image.'
        )
        return (
            turns + 'Text may be shown as images in a packed format:\n' + lines + escapes + layout
            + ' ' + _REUSE.format(packed='images') + '\n\n' + OFFLINE_NOTE
        )  # fmt: skip
    turns = _TURNS.format(
        shown='in a packed text format in user messages', last=last, window=window,
        become='are packed together', header='its header, which always starts a new row',
    )  # fmt: skip
    lines = _LINES.format(
        marker='',
        rows='The text is cut into rows of at most 60 characters, one row per line of the '
        'message. When a row ends and the next row does not start with a marker or a header, the '
        'text simply continues: join the two rows directly, adding nothing.\n',
    )
    escapes = _ESCAPES.format(
        verb='shown (tabs, control characters, some symbols)', how='are written as', where='',
        unit='',
    )  # fmt: skip
    return (
        turns + 'The packed format:\n' + lines + escapes + ' '
        + _REUSE.format(packed='packed turns') + '\n\n' + OFFLINE_NOTE
    )  # fmt: skip


def packed_turn_count(turn: int, window: int) -> int:
    """Turns packed when the model writes `turn` (1-based) under window `window`."""
    assert window >= 2, f'a window below 2 never keeps a turn as a normal message, got {window}'
    if turn <= window:
        return 0
    return (window - 1) * (1 + (turn - window - 1) // (window - 1))


def prepare(
    messages: list[Message],
    window: int,
    pack_as: PackAs,
    g: Grid,
    max_image_to_text: float,
    cache: dict[str, Any],
) -> tuple[list[Message], list[bytes], dict[str, int]]:
    """Chat-template messages, the PNG of each image part in order, and counts: the system prompt
    with the note, the issue, one user message per packed turn, then the recent turns.

    A turn whose pages would cost at least `max_image_to_text` times its text tokens stays text
    (`as_text`) in both modes, so the image and text versions pack the same turns.
    """
    assert [m['role'] for m in messages[:2]] == ['system', 'user'], 'expected system, then issue'
    written = sum(1 for m in messages if m['role'] == 'assistant')
    recent = max(1, written - packed_turn_count(written + 1, window))
    system = messages[0] | {
        'content': messages[0]['content'] + '\n\n' + system_note(window, pack_as)
    }
    out: list[Message] = [system, messages[1]]
    pngs: list[bytes] = []
    counts = dict.fromkeys(('turns_rendered', 'turns_text'), 0)
    start = max(old_cutoff(messages, recent), 2)
    for number, turn in enumerate(split_turns(messages[2:start]), start=1):
        key = hashlib.sha256(json.dumps([number, turn], sort_keys=True).encode()).hexdigest()
        if key not in cache:
            cache[key] = pack_turn(number, turn, g, max_image_to_text)
        sections, pages = cache[key]
        counts['turns_rendered' if pages else 'turns_text'] += 1
        if not pages:
            out.append({'role': 'user', 'content': [{'type': 'text', 'text': as_text(sections)}]})
        elif pack_as == 'text':
            out.append({'role': 'user', 'content': page_text(sections, g)})
        else:
            out.append({'role': 'user', 'content': [{'type': 'image'} for _ in pages]})
            pngs.extend(pages)
    out.extend(messages[start:])
    return out, pngs, counts


def pack_turn(
    number: int, turn: list[Message], g: Grid, max_image_to_text: float
) -> tuple[list[Section], tuple[bytes, ...]]:
    """The turn's sections and its pages, or no pages if they aren't cheaper than its text or
    a line doesn't fit on a page."""
    sections = turn_sections(number, turn)
    try:
        pages = render_sections(sections, g)
    except ValueError:  # a single line too long for one page
        return sections, ()
    image_tokens = sum(image_cost(p.width_px, p.height_px).tokens for p in pages)
    if image_tokens >= max_image_to_text * count_text_tokens(as_text(sections)):
        return sections, ()
    return sections, tuple(p.png for p in pages)


def split_turns(messages: list[Message]) -> list[list[Message]]:
    """Consecutive messages grouped into turns, each starting at an assistant message."""
    turns: list[list[Message]] = []
    for message in messages:
        if message['role'] == 'assistant':
            turns.append([message])
            continue
        assert turns, f'a {message["role"]} message before the first assistant turn'
        turns[-1].append(message)
    return turns


def old_cutoff(messages: list[Message], recent_turns: int) -> int:
    """Index of the first message of the last `recent_turns` assistant turns."""
    assert recent_turns >= 1, f'at least the latest turn stays a normal message: {recent_turns}'
    assistants = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
    if len(assistants) < recent_turns:
        return 0
    return assistants[-recent_turns]


def turn_sections(number: int, turn: list[Message]) -> list[Section]:
    sections: list[Section] = []
    for message in turn:
        role = message['role']
        if role == 'assistant':
            if message.get('reasoning_content'):
                sections.append(('REASONING', lines_of(message['reasoning_content'])))
            if message.get('content'):
                sections.append(('MESSAGE', lines_of(message['content'])))
            for call in message.get('tool_calls') or []:
                arguments = call['function']['arguments']
                command = arguments.get('command') if isinstance(arguments, dict) else None
                text = command if isinstance(command, str) else json.dumps(arguments)
                sections.append((f'{call["function"]["name"].upper()} CALL', lines_of(text)))
        elif role == 'tool':
            sections.extend(observation_sections(message['content']))
        else:
            sections.append(('ENVIRONMENT', lines_of(message['content'])))
    # The turn number goes in the first header: a header of its own would take a whole row.
    first, lines = sections[0] if sections else ('', [])
    return [(f'TURN {number} · {first}'.rstrip(' ·'), lines), *sections[1:]]


def observation_sections(content: str) -> list[Section]:
    """An observation's output block(s) under headers with the exit code, and any other text
    (warnings, elision notes) under NOTE."""
    code = RETURNCODE.search(content)
    exit_label = f' (exit {code.group(1)})' if code else ''
    rest = RETURNCODE.sub('', content, count=1)
    sections: list[Section] = []
    leftover = []
    position = 0
    for match in OUTPUT_BLOCK.finditer(rest):
        leftover.append(rest[position : match.start()])
        position = match.end()
        tag, body = match.group(1), match.group(2)
        header = {'output': 'OUTPUT', 'output_head': 'OUTPUT START', 'output_tail': 'OUTPUT END'}[
            tag
        ]
        sections.append((header + (exit_label if tag != 'output_tail' else ''), lines_of(body)))
    leftover.append(rest[position:])
    note = '\n'.join(part.strip('\n') for part in leftover if part.strip())
    if note:
        sections.append(('NOTE', lines_of(note)))
    return sections or [('OUTPUT' + exit_label, [])]


def lines_of(text: str) -> list[str]:
    lines = text.split('\n')
    return lines[:-1] if lines and lines[-1] == '' else lines


def as_text(sections: list[Section]) -> str:
    return '\n'.join(f'{header}:\n' + '\n'.join(lines) for header, lines in sections) + '\n'
