# ruff: noqa: E501
"""Build the static HTML research blog for HuggingFace Spaces.

Generates:
  packages/vtc/blog/dist/index.html          Complete self-contained static research blog
  packages/vtc/blog/dist/README.md           HuggingFace Static Space metadata

Run from packages/vtc/:
  uv run python blog/build_blog.py

Or from repo root:
  packages/vtc/.venv/bin/python packages/vtc/blog/build_blog.py
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any

BLOG_DIR = Path(__file__).resolve().parent
VTC_ROOT = BLOG_DIR.parent
DIST_DIR = BLOG_DIR / 'dist'
RENDER_CONFIG_PATH = VTC_ROOT / 'configs' / 'render' / 'stitch-dejavu-12px-ls125-w60-c40-v0.yaml'

if str(VTC_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(VTC_ROOT / 'src'))

from vtc.render.config import load_render_config  # noqa: E402
from vtc.render.layouts.stitch import Cell, encode_sections, grid, wrap  # noqa: E402

# =============================================================================
# CENTRAL DATA BLOCK — edit pending [TBD] values here and re-run build_blog.py
# =============================================================================
DATA: dict[str, Any] = {
    # --- Draft inline slots (None renders as a highlighted [TBD] badge) ---
    'title_compaction_x': '1.8',
    'headline_max_compression': '3.86×',
    'headline_avg_compression': '1.78×',
    'glyph_compression': '3–4× compression',  # arXiv:2510.17800 abstract
    'datagen_est_compression': '2.02×',  # prompt-only peak ratio: L0 (24,635) / teacher-if-rendered (12,192) on 12 easy15 tasks
    'final_dataset_stats': '192 trajectories, 991 rows, 19.2M tokens',
    'final_avg_rows_per_task': '5.2',  # 991 / 192 = 5.16
    'skills_image_trend_note': 'Skill.png',  # arXiv:2611.26296 (Nov 2026) — see References
    # --- Author / links ---
    'author_name': 'Marcin Mazur',
    'author_year': '2026',
    'date_label': 'December 2026',
    'model_hf_url': 'https://huggingface.co/thinkingmachines/Inkling-2-Mini',
    # --- Vision token comparison (Inkling-2-Mini vs Qwen3.5 vs Muse Glimmer 30B) ---
    # Inkling-2-Mini: 40x40 px patches, no resize.
    # Qwen3.5: patch_size=16, spatial_merge_size=2 (32x32 px after smart_resize, transformers 5.26.0).
    # Muse Glimmer 30B: processor-measured counts from PLAN.md (28x28 px cells, 4096-cell cap).
    'vision_token_comparison': [
        # (label, inkling, qwen35, glimmer)
        ('512 × 512', 169, 256, 361),
        ('1280 × 720', 576, 880, 1196),
        ('1024 × 1024', 676, 1024, 1369),
        ('1920 × 1080', 1296, 2040, 2691),
        ('2048 × 2048', 2704, 4096, 4096),
    ],
    # --- Shuffled (main_full) vs Grouped (main_grouped) on easy15 (12 matched tasks, excl. sklearn-14710) ---
    # Computed directly from packages/vtc/runs/ & experiments/ records; compression = L0 avg peak / run avg peak.
    'shuffled_vs_grouped': [
        {
            'name': 'text (baseline)',
            'resolved': '11 / 12',
            'calls': 333,
            'completion': 106928,
            'avg_peak': 24635,
            'compression_vs_l0': '1.00×',
            'highlight': False,
        },
        {
            'name': 'text w8 (teacher)',
            'resolved': '11 / 12',
            'calls': 294,
            'completion': 95471,
            'avg_peak': 27255,
            'compression_vs_l0': '0.90×',
            'highlight': False,
        },
        {
            'name': 'image w8',
            'resolved': '11 / 12',
            'calls': 592,
            'completion': 184075,
            'avg_peak': 17984,
            'compression_vs_l0': '1.37×',
            'highlight': False,
        },
        {
            'name': 'Shuffled SFT',
            'resolved': '11 / 12',
            'calls': 521,
            'completion': 184029,
            'avg_peak': 16315,
            'compression_vs_l0': '1.51×',
            'highlight': False,
        },
        {
            'name': 'Grouped SFT',
            'resolved': '11 / 12',
            'calls': 318,
            'completion': 77039,
            'avg_peak': 11107,
            'compression_vs_l0': '2.22×',
            'highlight': True,
        },
    ],
    # --- Final eval results (50 held-out SWE-bench Verified: 40 easy + 10 medium, 3 seeds base & grouped62, 1 seed teacher) ---
    # For grouped62 seed 1, 2 medium tasks (django-13344, sympy-19495) timed out on the pre-uuid upload path;
    # their seed-1 metrics use their seed 2-3 means (unresolved in all seeds; conservative vs truncated logs).
    'final_results': [
        {
            'arm': 'text (baseline)',
            'seeds': '3 seeds',
            'resolved': '40.7 / 50',
            'calls': '2,039',
            'completion': '1,004,222',
            'avg_peak': '43,744',
            'compression': '1.00×',
            'highlight': False,
        },
        {
            'arm': 'text w8 (teacher)',
            'seeds': '1 seed',
            'resolved': '41 / 50',
            'calls': '1,774',
            'completion': '886,949',
            'avg_peak': '49,445',
            'compression': '0.88×',
            'highlight': False,
        },
        {
            'arm': 'Grouped SFT (image w8)',
            'seeds': '3 seeds*',
            'resolved': '39.0 / 50',
            'calls': '3,310',
            'completion': '1,552,963',
            'avg_peak': '24,635',
            'compression': '1.78×',
            'highlight': True,
        },
    ],
    'reproduce_command': (
        'git clone -b work https://github.com/martin503/halo.git\n'
        'cd halo/packages/vtc\n'
        '\n'
        '# Training (1x H200 on Modal)\n'
        'uv run modal run recipes/grouped62/modal_app.py --only prep_grouped --max-runs 1\n'
        'uv run modal run --detach recipes/grouped62/modal_app.py --only main_grouped --max-runs 1\n'
        '\n'
        '# Evaluation (1x B300 on Modal + Daytona, 50 held-out SWE-bench Verified tasks; repeat for --seed 1 2 3)\n'
        'uv run vtc eval configs/runs/final50-mini-l0-vllm-base.yaml --server configs/servers/b300-base-hub.yaml --seed 1 --max-tasks 50\n'
        'uv run vtc eval configs/runs/final50-mini-images-w8-vllm-grouped62.yaml --server configs/servers/b300-grouped62-hub.yaml --seed 1 --max-tasks 50'
    ),
}

# =============================================================================
# DEMO CODE FOR CONTINUOUS STITCH ANIMATION (computed with real stitch.py)
# =============================================================================
ANIM_HEADER = 'TURN 4 · OUTPUT (exit 0)'
ANIM_CODE_LINES = [
    'class StitchRenderer:',
    '    def wrap_stream(self, cells, width=60):',
    '        rows, start = [], 0',
    '        while start < len(cells):',
    '            end = min(start + width, len(cells))',
    '            if end < len(cells):',
    '                tag = cells[start:end]  # slice [1:3]',
    '                if "\\t" in tag:\tpass',
    '                rows.append(tag)',
    '            start = end',
    '        return rows',
    '',
    '    def pack_turn(self, number, turn):',
    '        return render_sections(turn_sections(number))',
]


def fmt_slot(value: str | None, hint: str = 'TBD') -> str:
    if value is None:
        return f'<span class="tbd">[{html.escape(hint)}]</span>'
    return f'<span class="val">{html.escape(str(value))}</span>'


def fmt_cell(value: str | None, hint: str = 'TBD') -> str:
    if value is None:
        return f'<span class="tbd">[{html.escape(hint)}]</span>'
    return html.escape(str(value))


# =============================================================================
# BUILD REAL CONTINUOUS ANIMATION GEOMETRY FROM stitch.py
# =============================================================================
def build_render_anim_payload() -> dict[str, Any]:
    """Run real stitch.encode_sections + stitch.wrap and map every cell across all 4 acts."""
    cfg = load_render_config(RENDER_CONFIG_PATH)
    g = grid(cfg)
    col_chars = cfg.column_chars  # 60
    entries = encode_sections([(ANIM_HEADER, ANIM_CODE_LINES)], g)
    packed_rows = wrap(entries, col_chars)

    # Track per-cell origin coordinates in Act 0 (raw code) and Act 1 (left-shifted + [N:K] markers).
    # entries[0] is the header; entries[1:] correspond 1-to-1 with ANIM_CODE_LINES.
    cell_meta: dict[int, dict[str, Any]] = {}
    indent_guides: list[dict[str, Any]] = []

    # Map every cell by its exact object identity in entries (since wrap preserves the exact Cell objects).
    for idx, cell in enumerate(entries[0]):
        cell_meta[id(cell)] = {
            'role': 'header',
            'line': -1,
            'raw_col': idx,
            'shift_col': idx,
        }

    for line_idx, (raw_line, entry) in enumerate(zip(ANIM_CODE_LINES, entries[1:], strict=True)):
        stripped = raw_line.lstrip(' ')
        indent = len(raw_line) - len(stripped)
        if indent > 0:
            indent_guides.append({'line': line_idx, 'indent': indent})

        marker_len = sum(1 for c in entry if c.kind in ('open', 'number', 'sep', 'indent', 'close'))
        # Walk entry cells: first marker_len cells are [N:K], rest are content/escape units.
        raw_c = indent
        shift_c = 0
        i = 0
        while i < len(entry):
            c: Cell = entry[i]
            if i < marker_len:
                cell_meta[id(c)] = {
                    'role': 'marker',
                    'line': line_idx,
                    'raw_col': i,  # pops in at col 0..marker_len-1
                    'shift_col': shift_c,
                }
                shift_c += 1
                i += 1
            elif c.kind == 'escape':
                # All cells in this escape unit came from 1 raw character (e.g. '\t') at raw_c
                u = c.unit
                start_i = i
                while i < len(entry) and entry[i].unit == u:
                    cell_meta[id(entry[i])] = {
                        'role': 'escape',
                        'line': line_idx,
                        'raw_col': raw_c + (i - start_i),
                        'shift_col': shift_c,
                    }
                    shift_c += 1
                    i += 1
                raw_c += 1  # tab took 1 slot in raw view (drawn as arrow glyph)
            else:
                cell_meta[id(c)] = {
                    'role': 'text',
                    'line': line_idx,
                    'raw_col': raw_c,
                    'shift_col': shift_c,
                }
                raw_c += 1
                shift_c += 1
                i += 1

    # Now walk packed_rows and group contiguous cells with same (role, line, pack_row) into runs.
    n_rows = len(packed_rows)
    per_col = math.ceil(n_rows / 2)
    runs: list[dict[str, Any]] = []
    red_fills: list[dict[str, Any]] = []

    for r_idx, row in enumerate(packed_rows):
        col_idx = r_idx // per_col
        col_row = r_idx % per_col
        c_pos = 0
        while c_pos < len(row):
            first = row[c_pos]
            m0 = cell_meta[id(first)]
            end = c_pos + 1
            while end < len(row):
                nxt = row[end]
                mn = cell_meta[id(nxt)]
                if (
                    mn['role'] == m0['role']
                    and mn['line'] == m0['line']
                    and mn['shift_col'] == m0['shift_col'] + (end - c_pos)
                    and mn['raw_col'] == m0['raw_col'] + (end - c_pos)
                ):
                    end += 1
                else:
                    break
            text = ''.join(cell.glyph for cell in row[c_pos:end])
            runs.append(
                {
                    'text': text,
                    'role': m0['role'],
                    'line': m0['line'],
                    'rawCol': m0['raw_col'],
                    'shiftCol': m0['shift_col'],
                    'packRow': r_idx,
                    'packCol': c_pos,
                    'colIdx': col_idx,
                    'colRow': col_row,
                }
            )
            c_pos = end

        if r_idx < n_rows - 1 and len(row) < col_chars:
            red_fills.append(
                {
                    'packRow': r_idx,
                    'startCol': len(row),
                    'endCol': col_chars,
                    'colIdx': col_idx,
                    'colRow': col_row,
                }
            )

    return {
        'colChars': col_chars,
        'nLines': len(ANIM_CODE_LINES),
        'nRows': n_rows,
        'perCol': per_col,
        'indentGuides': indent_guides,
        'runs': runs,
        'redFills': red_fills,
    }


# =============================================================================
# SVG CHART BUILDERS (STRICTLY <= 760px TEXT WIDTH)
# =============================================================================
def build_vision_tokens_svg() -> str:
    """Grouped bar chart: Inkling-2-Mini vs Qwen3.5 vs Muse Glimmer 30B (no brackets, no table)."""
    rows = DATA['vision_token_comparison']
    max_val = max(max(r[1], r[2], r[3]) for r in rows)
    svg_w, svg_h = 720, 295
    margin_l, margin_r, margin_t, margin_b = 58, 16, 44, 38
    plot_w = svg_w - margin_l - margin_r
    plot_h = svg_h - margin_t - margin_b
    y_max = math.ceil(max_val / 1000) * 1000  # 5000

    parts = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" '
        'aria-label="Vision tokens per image across resolutions for Inkling-2-Mini, Qwen3.5, and Muse Glimmer 30B">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        # Clean legend without any brackets
        f'<rect x="{margin_l}" y="12" width="11" height="11" rx="2" fill="#194bd7"/>',
        f'<text x="{margin_l + 17}" y="22" class="svg-legend">Inkling-2-Mini</text>',
        f'<rect x="{margin_l + 132}" y="12" width="11" height="11" rx="2" fill="#64748b"/>',
        f'<text x="{margin_l + 149}" y="22" class="svg-legend">Qwen3.5</text>',
        f'<rect x="{margin_l + 228}" y="12" width="11" height="11" rx="2" fill="#cbd5e1"/>',
        f'<text x="{margin_l + 245}" y="22" class="svg-legend">Muse Glimmer 30B</text>',
    ]

    for tick in range(0, y_max + 1, 1000):
        y = margin_t + plot_h - (tick / y_max) * plot_h
        parts.append(
            f'<line x1="{margin_l}" y1="{y:.1f}" x2="{svg_w - margin_r}" y2="{y:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="svg-axis">{tick:,}</text>'
        )

    parts.append(
        f'<text x="14" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {margin_t + plot_h / 2:.1f})" class="svg-axis-title">Vision tokens</text>'
    )

    group_w = plot_w / len(rows)
    bar_w = 28
    gap = 5
    colors = ('#194bd7', '#64748b', '#cbd5e1')
    val_classes = ('svg-val-ink', 'svg-val-muted', 'svg-val-light')

    for idx, (label, ink, qwen, glim) in enumerate(rows):
        cx = margin_l + group_w * (idx + 0.5)
        vals = (ink, qwen, glim)
        total_w = 3 * bar_w + 2 * gap
        x0 = cx - total_w / 2

        for j, v in enumerate(vals):
            bx = x0 + j * (bar_w + gap)
            bh = (v / y_max) * plot_h
            by = margin_t + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{colors[j]}"/>'
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="{val_classes[j]}">{v:,}</text>'
            )

        parts.append(
            f'<text x="{cx:.1f}" y="{margin_t + plot_h + 20}" text-anchor="middle" class="svg-cat">{label}</text>'
        )

    parts.append('</svg>')
    return f"""
<figure class="figure">
  {''.join(parts)}
  <figcaption>
    <strong>Figure 1.</strong> Visual patch tokens per image across standard resolutions. Inkling-2-Mini uses 40×40 px patches with no resizing (+3 message tokens per image), Qwen3.5 uses 32×32 px merged cells, and Muse Glimmer 30B uses 28×28 px cells capped at 4,096.
  </figcaption>
</figure>
"""


def build_grouped_comparison_svg() -> str:
    """Horizontal bar chart: average peak context on validation data (easy15, 12 tasks)."""
    rows = DATA['shuffled_vs_grouped']
    svg_w, svg_h = 720, 224
    margin_l, margin_r, margin_t = 186, 118, 38
    row_h = 34
    max_peak = max(r['avg_peak'] for r in rows)
    bar_max_w = svg_w - margin_l - margin_r

    parts = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" '
        'aria-label="Peak context on validation data across 12 matched easy15 instances">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_l}" y="22" class="svg-legend">Peak context on validation data (average peak tokens, lower = more compression)</text>',
    ]

    for idx, r in enumerate(rows):
        y = margin_t + idx * row_h
        w = (r['avg_peak'] / max_peak) * bar_max_w
        fill = '#194bd7' if r['highlight'] else ('#cd1414' if 'Shuffled' in r['name'] else '#94a3b8')
        text_cls = 'svg-label-bold' if r['highlight'] else 'svg-label'
        parts.append(
            f'<text x="{margin_l - 10}" y="{y + 15}" text-anchor="end" class="{text_cls}">'
            f'{html.escape(r["name"])}</text>'
        )
        parts.append(
            f'<rect x="{margin_l}" y="{y + 3}" width="{w:.1f}" height="17" rx="2" fill="{fill}"/>'
        )
        parts.append(
            f'<text x="{margin_l + w + 7:.1f}" y="{y + 15}" class="{text_cls}">'
            f'{r["avg_peak"]:,} ({html.escape(r["compression_vs_l0"])})</text>'
        )

    parts.append('</svg>')
    return '\n'.join(parts)


# =============================================================================
# CONTINUOUS AUTO-LOOPING ANIMATION 1: REAL MOTION ON <canvas>
# =============================================================================
def build_render_animation_html() -> str:
    return """
<figure class="figure anim-card" id="fig-render-anim">
  <div class="anim-header">
    <div class="anim-title-row">
      <span class="anim-kicker">Rendering</span>
      <span class="anim-stage-label" id="render-stage-label">Raw indented code</span>
    </div>
  </div>
  <div class="canvas-wrap">
    <canvas id="render-canvas" width="722" height="336" aria-label="Continuous animation of code collapsing into stitch multi-column layout"></canvas>
  </div>
  <figcaption>
    <strong>Figure 2.</strong> You can check exactly what stays as text and what gets rendered in the <a href="#appendix-what-renders">appendix</a>.
  </figcaption>
</figure>
"""


# =============================================================================
# CONTINUOUS AUTO-LOOPING ANIMATION 2: MINIMALIST W=8 CANVAS
# =============================================================================
def build_w8_animation_html() -> str:
    return """
<figure class="figure anim-card" id="fig-w8-anim">
  <div class="anim-header">
    <div class="anim-title-row">
      <span class="anim-kicker">Block Schedule (W = 8)</span>
      <span class="anim-stage-label" id="w8-stage-label">1 / 4 · Turns 1–8 generate as text</span>
    </div>
  </div>
  <div class="canvas-wrap">
    <canvas id="w8-canvas" width="722" height="224" aria-label="Continuous animation of W=8 block compaction into images and SFT rows"></canvas>
  </div>
  <figcaption>
    <strong>Figure 3.</strong> Block compaction at <code>W = 8</code>. Whenever 8 turns sit in text, the oldest 7 squeeze into whole-turn images while the 8th stays text (no grad in the next row), yielding one SFT sample per block.
  </figcaption>
</figure>
"""


# =============================================================================
# TABLES (ALL STRICTLY <= 760px TEXT WIDTH)
# =============================================================================
def build_render_config_card_html() -> str:
    """Simple 2-row table (header + values) dropping Config ID, Patch grid, and notes."""
    return """
<figure class="figure">
  <div class="table-wrap">
    <table class="data-table compact center-table">
      <thead>
        <tr>
          <th>Font</th>
          <th>Size</th>
          <th>Line spacing</th>
          <th>Col width</th>
          <th>Markers</th>
          <th>Short rows</th>
          <th>Escapes</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>DejaVu Mono</td>
          <td><code>12 px</code></td>
          <td><code>1.25</code></td>
          <td><code>60 chars</code></td>
          <td>Blue <code>[N:K]</code></td>
          <td>Red fill</td>
          <td>Purple</td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption>
    <strong>Table 1.</strong> Final stitch rendering configuration (max 1800×1800 px, block window <code>W = 8</code>).
  </figcaption>
</figure>
"""


def build_shuffled_vs_grouped_html() -> str:
    rows_html = []
    for r in DATA['shuffled_vs_grouped']:
        tr_cls = ' class="row-highlight"' if r['highlight'] else ''
        rows_html.append(
            f'<tr{tr_cls}>'
            f'<td>{html.escape(r["name"])}</td>'
            f'<td class="num">{html.escape(r["resolved"])}</td>'
            f'<td class="num">{r["calls"]:,}</td>'
            f'<td class="num">{r["completion"]:,}</td>'
            f'<td class="num">{r["avg_peak"]:,}</td>'
            f'<td class="num">{html.escape(r["compression_vs_l0"])}</td>'
            f'</tr>'
        )
    return f"""
<figure class="figure">
  {build_grouped_comparison_svg()}
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Run</th>
          <th class="num">Score</th>
          <th class="num">Calls</th>
          <th class="num">Completion tokens</th>
          <th class="num">Avg peak ctx</th>
          <th class="num">Compression</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
  <figcaption>
    <strong>Figure 4 &amp; Table 2.</strong> Compression is defined as <code>text (baseline)</code> average peak context divided by each run's average peak context. <code>text (baseline)</code> is base Inkling-2-Mini in standard text mode; <code>text w8 (teacher)</code> packs older turns in the W=8 layout as plain page text (data-generation setting); <code>image w8</code> renders those packed turns as images zero-shot with the base model.
  </figcaption>
</figure>
"""


def build_final_results_html() -> str:
    rows_html = []
    for r in DATA['final_results']:
        tr_cls = ' class="row-highlight"' if r['highlight'] else ''
        rows_html.append(
            f'<tr{tr_cls}>'
            f'<td>{html.escape(r["arm"])}</td>'
            f'<td class="seeds-col"><code>{html.escape(r["seeds"])}</code></td>'
            f'<td class="num">{fmt_cell(r["resolved"])}</td>'
            f'<td class="num">{fmt_cell(r["calls"])}</td>'
            f'<td class="num">{fmt_cell(r["completion"])}</td>'
            f'<td class="num">{fmt_cell(r["avg_peak"])}</td>'
            f'<td class="num">{fmt_cell(r["compression"])}</td>'
            f'</tr>'
        )
    return f"""
<figure class="figure">
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Run</th>
          <th class="seeds-col">Seeds</th>
          <th class="num">Score</th>
          <th class="num">Calls</th>
          <th class="num">Completion tokens</th>
          <th class="num">Avg peak ctx</th>
          <th class="num">Compression</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
  <figcaption>
    <strong>Table 3.</strong> Final evaluation on 50 fresh held-out SWE-bench Verified tasks (40 easy, 10 medium; 0 repo overlap with training), reported as per-seed means. Easy tasks are those <code>text w8 (teacher)</code> finished within a 65k-token context window; medium tasks overflowed 65k and finished within 150k (sampled regardless of pass/fail). <sup>*</sup>In Grouped SFT seed 1, two medium tasks timed out before the page-ID caching fix and use their seed 2–3 means (unresolved across all seeds).
  </figcaption>
</figure>
"""


# =============================================================================
# REFERENCES & CITATION
# =============================================================================
def build_references_html() -> str:
    return """
<ol class="ref-list">
  <li id="ref-glyph">
    Jiale Cheng, Yusen Liu, Xinyu Zhang, Yulin Fei, Wenyi Hong, Ruiliang Lyu, Weihan Wang, Zhe Su, Xiaotao Gu, Xiao Liu, Yushi Bai, Jie Tang, Hongning Wang, and Minlie Huang (2025).
    <em>Glyph: Scaling Context Windows via Visual-Text Compression</em>.
    <a href="https://arxiv.org/abs/2510.17800" target="_blank" rel="noopener">arXiv:2510.17800</a>.
  </li>
  <li id="ref-deepseek-ocr">
    Haoran Wei, Yaofeng Sun, and Yukun Li (2025).
    <em>DeepSeek-OCR: Contexts Optical Compression</em>.
    <a href="https://arxiv.org/abs/2510.18234" target="_blank" rel="noopener">arXiv:2510.18234</a>.
  </li>
  <li id="ref-caps">
    <em>Reading is not Reasoning: Bridging the Agentic Policy Gap in Vision–Text Compression (CAPS)</em> (2026).
    <a href="https://arxiv.org/abs/2608.08960" target="_blank" rel="noopener">arXiv:2608.08960</a>.
  </li>
  <li id="ref-tracelite">
    <em>TraceLite: Efficient Trace Reduction for SWE Agents via Optical Compression and Redundancy Removal</em> (2026).
    <a href="https://arxiv.org/abs/2610.28612" target="_blank" rel="noopener">arXiv:2610.28612</a>.
  </li>
  <li id="ref-swe-rebench">
    Nebius / Ibragim Badertdinov et al. (2026).
    <em>SWE-rebench V2.1</em> (CC-BY-4.0).
    <a href="https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1" target="_blank" rel="noopener">huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1</a>
    (Harbor mirror: <code>ibragim-bad/SWE-rebench-V2.1-harbor</code>, commit <code>0e0ee91c</code>).
  </li>
  <li id="ref-swebench">
    Carlos E. Jimenez et al. (2024).
    <em>SWE-bench Verified</em>.
    <a href="https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified" target="_blank" rel="noopener">princeton-nlp/SWE-bench_Verified</a>.
  </li>
  <li id="ref-inkling">
    Thinking Machines (2026).
    <em>Inkling-2-Mini</em> &amp; <em>Inkling-2-Small</em>.
    <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini" target="_blank" rel="noopener">thinkingmachines/Inkling-2-Mini</a> (rev <code>fcd43a4</code>).
  </li>
  <li id="ref-halo">
    White Circle (2026).
    <em>Halo: Distributed LLM Alignment Toolkit</em>.
    <a href="https://github.com/whitecircle/halo" target="_blank" rel="noopener">github.com/whitecircle/halo</a>.
  </li>
  <li id="ref-caveman">
    Julius Brussee (2026).
    <em>caveman</em> (MIT / Apache-2.0 Engine <code>bin-v5.1.0</code>).
    <a href="https://github.com/JuliusBrussee/caveman" target="_blank" rel="noopener">github.com/JuliusBrussee/caveman</a>.
  </li>
  <li id="ref-skill-png">
    Maximilian Seeth, Chengzhi Martin Hu, Marie Kempkes, Paul Röttger, and Leo Schwinn (2026).
    <em>Skill.png: Learning Agent Skills in Pixel Space</em>.
    <a href="https://arxiv.org/abs/2611.26296" target="_blank" rel="noopener">arXiv:2611.26296</a>.
  </li>
  <li id="ref-pixel-is-all-you-need">
    Jie Chu, Haoting Shi, Fucheng Zhang, Jiawei Liu, Junwei Liao, Ying Wen, and Muning Wen (2026).
    <em>Pixel is All You Need</em>.
    <a href="https://arxiv.org/abs/2611.22820" target="_blank" rel="noopener">arXiv:2611.22820</a>.
  </li>
</ol>
"""


def build_citation_html() -> str:
    return f"""
<div class="citation-box">
  <div class="citation-label">Citation</div>
  <pre><code>@misc{{mazur{DATA['author_year']}vtc,
  author = {{{html.escape(DATA['author_name'])}}},
  title  = {{Visual-Text Context Compression for SWE Agents on Inkling-2-Mini}},
  year   = {{{DATA['author_year']}}},
  note   = {{White Circle Halo Competition (ft-inkling track)}}
}}</code></pre>
  <div class="team-lead">Team lead: @martin503</div>
</div>
"""


# =============================================================================
# APPENDIX SECTIONS
# =============================================================================
def build_appendix_html() -> str:
    repro_cmd = (
        html.escape(DATA['reproduce_command'])
        if DATA['reproduce_command']
        else '[TBD: final reproduce command from public submission repository]'
    )
    return f"""
<section class="appendix" id="appendix">
  <h2>Appendix</h2>

  <h3 id="appendix-halo">A.1 Improvements to Inkling-2-Mini training in Halo (and why I needed them)</h3>
  <p>
    Out of the box on Halo 1.3.0, Inkling-2-Mini LoRA SFT peaked at 19,155-token image rows on a single H200 (26k OOMed), whereas <code>W = 8</code> SFT rows reach up to 60k tokens and carry repeated turns that must not be trained twice. Five modular changes in Halo (plus one serving fix) raised single-H200 capacity by <strong>&gt;4×</strong> (to <strong>79,991 tokens</strong>, cutting per-token activation cost from 2.92 to 1.08 MiB/token) and sped up 26k steps by 6%:
  </p>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Halo change</th>
          <th>Why I needed it</th>
          <th class="num">Max row (H200)</th>
          <th class="num">26k alloc / speed</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Unmodified Halo 1.3.0</td>
          <td>Materialized fp32 logits over 199,998 vocab OOMed at 26k</td>
          <td class="num">19,155 tok</td>
          <td class="num">OOM (132.7 GiB @ 19k)</td>
        </tr>
        <tr>
          <td><strong>1. Fused Linear CE for Inkling 2</strong></td>
          <td>Enabled Liger fused linear cross-entropy with logit softcapping (30) and vocabulary cut; cut 27.6 GiB at 19k and fixed token accuracy metrics</td>
          <td class="num">26,272 tok</td>
          <td class="num">124.2 GiB · 1,990 t/s</td>
        </tr>
        <tr>
          <td><strong>2. In-checkpoint looped message read</strong></td>
          <td>Memory snapshots showed 24 looped-pass message reads ran outside each layer's checkpoint (1.69 MiB/tok fp32); moved inside each checkpoint bit-identically</td>
          <td class="num">—</td>
          <td class="num">83.1 GiB · 1,975 t/s</td>
        </tr>
        <tr>
          <td><strong>3. Fused Triton softcapped SwiGLU</strong></td>
          <td>Added a fused Triton softcapped SiLU combine for Inkling 2 experts; removed eager fp32 expert GLU intermediates (−0.24 MiB/tok, +6% speed)</td>
          <td class="num"><strong>79,991 tok</strong></td>
          <td class="num"><strong>76.9 GiB · 2,109 t/s</strong></td>
        </tr>
        <tr>
          <td><strong>4. Relative-flex query spans + ZeRO-3</strong></td>
          <td>Rows &gt;87,381 tok hit illegal memory access from 32-bit offsets in FlexAttention; query-span splitting enabled <strong>99,242 tok</strong> on 2× H200 ZeRO-3</td>
          <td class="num">99,242 tok (2×)</td>
          <td class="num">58.5 GiB/GPU</td>
        </tr>
        <tr>
          <td><strong>5. Per-message loss masking</strong></td>
          <td>Added OpenAI-style per-message <code>weight: 0 | 1</code> support on Halo's VLM collator path to mask carried turns (~1 in 8) and 162 judge-flagged turns without changing prompt tokens</td>
          <td class="num">Exact parity</td>
          <td class="num">0 overhead</td>
        </tr>
        <tr>
          <td><strong>6. vLLM 1152-width serving fix</strong></td>
          <td>Halo's patched vLLM kernel assumed expert widths divisible by 256, crashing on Mini's 1152 width; one-line fix selects block size 128</td>
          <td class="num">Unblocked eval</td>
          <td class="num">Verified parity</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3 id="appendix-layouts">A.2 Layout try-outs &amp; why Mini could not read 10 px well</h3>
  <p>
    Before settling on 12 px / line spacing 1.25 stitch pages, I ran readback, AST-graded comprehension, marker, and agent-ladder sweeps across Muse Glimmer 30B, Inkling-2-Mini, and Inkling-2-Small:
  </p>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Experiment / Condition</th>
          <th>Compression</th>
          <th>Key finding</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Muse Glimmer 30B vs Inkling-2-Mini</strong> (30 snippets, 12 px plain + indent)</td>
          <td>0.93× vs 2.26×</td>
          <td>Glimmer's 28×28 cells never cleared 1.5× with content &gt; 0.75; Inkling's 40×40 patches gave ~2.4× higher compression at equal legibility (content 0.856, indent 0.951, char 0.953)</td>
        </tr>
        <tr>
          <td><strong>Line markers</strong> (transcription over 30 snippets)</td>
          <td>Equal cells</td>
          <td>Unicode <code>⏎N│K│</code> was nearly invisible (marker recall <strong>0.024</strong> on Inkling); ASCII <code>[N:K]</code> jumped recall 24× to <strong>0.566</strong> (0.782 on Glimmer). Later 12 px probe confirmed blue/black <code>[N:K]</code> beat coloured dots and badges (15–19 vs 2–3 finished of 79)</td>
        </tr>
        <tr>
          <td><strong>Line spacing 1.0 vs 1.25</strong> (134 AST-graded whole-file questions)</td>
          <td>2.29× → 1.84×</td>
          <td>At spacing 1.0, 8/33 line-number lookups were off by one (0.758); spacing 1.25 raised line-number accuracy to <strong>0.939</strong> (overall 0.910 → <strong>0.963</strong>) and cut completion tokens from 145.7k to 94.6k. Zebra shading did not help</td>
        </tr>
        <tr>
          <td><strong>10 px vs 12 px full-packed on Mini</strong> (79 snippets, effort high)</td>
          <td>2.57× vs 2.07×</td>
          <td>At 10 px, Mini collapsed on exact copy (0–20% exact on bracket/escape lines; only 5–7/79 finished within 16k tokens). At 12 px / ls 1.25, finished replies hit <strong>1.00</strong> line lookup, <strong>1.00</strong> indentation, and 0.99 char accuracy on row-crossing lines. Mini and Small share a near-identical vision encoder (cosine <strong>0.9993–0.9999</strong>) with separate projectors — Small finished 35/79 vs Mini's 6/79 at 12 px / 1.0, showing the gap is projector/LM-side</td>
        </tr>
        <tr>
          <td><strong>Keeping latest turns as text (<code>k = 0</code> vs <code>k ≥ 1</code>)</strong></td>
          <td>1.47×–1.79×</td>
          <td>Rendering the latest observation (<code>k = 0</code>) caused wrapped layouts to collapse zero-shot (2/15 half-packed, 5/15 full-packed — Mini thought wrapped rows were truncated). Keeping recent turns in text restored 13–14/15 with 0 failed edits</td>
        </tr>
        <tr>
          <td><strong>Other micro-optimizations tested</strong></td>
          <td>—</td>
          <td>Collapsing interior space runs of 2+ saved only 1.0–1.4% of image tokens (dropped); adaptive column width saved ~2% of prompt tokens (dropped); red short-row fill was neutral on probes and kept for clarity</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3 id="appendix-what-renders">A.3 What gets rendered vs. kept as text</h3>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Conversation part</th>
          <th>Format</th>
          <th>Details</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>System prompt + tool schema + <code>W = 8</code> reading note + offline note</td>
          <td><strong>Always text</strong></td>
          <td>Inkling's template refuses images in system messages; kept verbatim so it stays prefix-cached</td>
        </tr>
        <tr>
          <td>Initial user issue / problem statement</td>
          <td><strong>Always text</strong></td>
          <td>Usually 10–14% of prompt; kept exact so paths, tracebacks, and specs are never misread</td>
        </tr>
        <tr>
          <td>Old turns (folded in blocks of <code>W − 1 = 7</code>)</td>
          <td><strong>Stitch page image(s)</strong> in a <code>user</code> message</td>
          <td>Bundles assistant + tool messages under dark-gray headers: <code>TURN N · REASONING</code>, <code>MESSAGE</code>, <code>BASH CALL</code>, <code>OUTPUT (exit N)</code>, <code>OUTPUT START</code> / <code>OUTPUT END</code>, <code>NOTE</code>, <code>ENVIRONMENT</code>. Falls back to text if rendering would not save tokens</td>
        </tr>
        <tr>
          <td>Most recent <code>1</code> to <code>7</code> turns (active window)</td>
          <td><strong>Always text</strong></td>
          <td>Preserves exact byte strings for active edits and keeps the packed image prefix frozen for 7 calls</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3 id="appendix-caveman">A.4 Experiments with Caveman</h3>
  <p>
    I tested three orthogonal text-compression ideas inspired by <a href="https://github.com/JuliusBrussee/caveman" target="_blank" rel="noopener">caveman</a> to see if they stacked with visual compression — none were adopted:
  </p>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Experiment</th>
          <th>What I tested</th>
          <th>Measured result</th>
          <th>Why not adopted</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Caveman / Ultracave prompt note</strong></td>
          <td>Terse-writing style note applied to reasoning + messages on Small (<code>W = 8</code>)</td>
          <td>Both <strong>14/15</strong> resolved, fewer calls (384 / 428 vs 533), median thinking 444 → 344.5 chars, mean 863 → 821 (−5%)</td>
          <td>Shrank routine thoughts slightly but not long deliberations or per-step context; would also lock the note into eval prompts</td>
        </tr>
        <tr>
          <td><strong>Cavewoman POS stripping</strong></td>
          <td>Offline spaCy POS stripping (L1–L4) on old turns' reasoning before rendering</td>
          <td>Prompt tokens × 0.987 (L1), 0.972 (L2), 0.958 (L3), 0.907 (L4: first 15 words)</td>
          <td>Old reasoning (already images) is &lt;10% of prompt; L2/L3 stripped negations; savings below run-to-run noise</td>
        </tr>
        <tr>
          <td><strong>Caveman Engine tool compressors</strong></td>
          <td><code>caveman-engine bin-v5.1.0</code> over 1,619 tool outputs from 40 Mini training trajectories</td>
          <td>Cut image SFT rows by <strong>13.7%</strong> (median 11.8%), page-text prompts by 16.6%</td>
          <td><strong>95% of saving</strong> came from the <code>code</code> compressor replacing function bodies with <code>...</code>; safe compressors saved &lt;1%</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3 id="appendix-hyperparams">A.5 Reproduction</h3>
  <p>
    All Halo changes, data-generation scripts, rendering configs, and evaluation recipes live in <a href="https://github.com/martin503/halo/tree/work/packages/vtc" target="_blank" rel="noopener">github.com/martin503/halo</a> (branch <code>work</code>), and the released Grouped SFT adapter is hosted at <a href="https://huggingface.co/m6rtine/vtc" target="_blank" rel="noopener">huggingface.co/m6rtine/vtc</a>.
  </p>
  <div class="table-wrap">
    <table class="data-table compact kv-table">
      <thead>
        <tr>
          <th>Setting</th>
          <th>Value</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Model &amp; revision</td><td><code>thinkingmachines/Inkling-2-Mini</code> @ <code>fcd43a4241eb71e9f56f5f4d4bb125438cc613d9</code></td></tr>
        <tr><td>Hardware &amp; image</td><td>1× NVIDIA H200 (140.4 GiB) on Modal · <code>halo:hopper-1.3.0</code></td></tr>
        <tr><td>PEFT / LoRA</td><td><code>r = 16</code>, <code>alpha = 32</code>, <code>dropout = 0.0</code> on text attention (q/k/v/r/o), attention output gate, and native grouped routed experts</td></tr>
        <tr><td>Loss &amp; memory</td><td>Fused linear cross-entropy, reentrant gradient checkpointing, no packing, <code>max_length: 52000</code></td></tr>
        <tr><td>Batching &amp; sampler</td><td>Micro-batch <code>1</code>, gradient accumulation <code>16</code>, sequential sampler over greedily grouped 16-row trajectory windows (61 full windows + 15-row final window; mean 3.1 trajectories/window)</td></tr>
        <tr><td>LR schedule</td><td>Peak LR <code>3e-4</code>, <code>constant_with_warmup</code> (<code>10</code> warmup steps) → <strong>62 steps</strong> (1 epoch)</td></tr>
        <tr><td>Dataset</td><td>192 Mini trajectories (991 rows, 19.2M tokens; 503 easy / 488 medium rows); carried turns masked with weight 0; 8 held-out Mini trajectories (60 rows, 1.2M tokens)</td></tr>
        <tr><td>Seed</td><td><code>20261210</code></td></tr>
      </tbody>
    </table>
  </div>
  <pre class="cmd-pre"><code>{repro_cmd}</code></pre>

  <h3 id="appendix-platforms">A.6 Platforms used &amp; cost breakdown</h3>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Platform</th>
          <th>What ran there</th>
          <th class="num">Spend</th>
          <th>Why</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Modal</strong></td>
          <td>Halo LoRA SFT on 1× H200 (plus 2× H200 memory sweeps), Halo CPU/GPU test suites, B200 &amp; B300 vLLM LoRA eval servers, early SWE-bench sandboxes</td>
          <td class="num">$256.79</td>
          <td>Fast container launches over the official Halo Hopper image, persistent volume storage for weights/checkpoints, and B200/B300 (SM100/SM103) availability required for Inkling-2-Mini expert LoRA serving</td>
        </tr>
        <tr>
          <td><strong>Nebius Token Factory</strong></td>
          <td>Inkling-2-Small (native NVFP4) agent generation on hard and Mini-unresolved training tasks</td>
          <td class="num">$117.90</td>
          <td>High-context (250k) OpenAI-compatible serving of Inkling-2-Small for generating the hard-tier traces</td>
        </tr>
        <tr>
          <td><strong>Daytona</strong></td>
          <td>Offline Docker sandboxes for SWE-rebench V2.1 data generation, SWE-bench Verified evaluations, and test grading</td>
          <td class="num">$77.02</td>
          <td>Built-in outbound network blocking without patching task images, clean bash conda environment activation, and up to 30 concurrent sandboxes</td>
        </tr>
        <tr>
          <td><strong>Tinker</strong></td>
          <td>Inkling-2-Mini free (65k) &amp; paid (262k) sampling and early Inkling-2-Small layout sweeps</td>
          <td class="num">$58.66</td>
          <td>Token-level prompt API matching the local processor exactly, image prefix caching, and a free 65k tier for probes and easy-tier generation</td>
        </tr>
        <tr>
          <td><strong>Hugging Face</strong></td>
          <td>HF Jobs (1× H200 parity &amp; ablation training runs), base model weights, SWE-rebench V2.1 / SWE-bench Verified datasets, public adapter &amp; dataset hosting, and this static Space</td>
          <td class="num">$14.77</td>
          <td>On-demand H200 training via HF Jobs plus public distribution for weights, datasets, and writeup</td>
        </tr>
        <tr>
          <td><strong>Baseten</strong></td>
          <td>Model APIs for automated trajectory quality auditing (Kimi K3.1 Pro and GLM 5.4 across all 424 resolved trajectories)</td>
          <td class="num">$12.98</td>
          <td>Hosted inference for Kimi K3.1 Pro's deep thinking, catching flailing, fix-hunting, and false claims missed by heuristics</td>
        </tr>
        <tr>
          <td><strong>OpenRouter (DeepInfra)</strong></td>
          <td>Early readback probes on Muse Glimmer 30B before switching to Inkling-2-Mini</td>
          <td class="num">$2.69</td>
          <td>Pinned bf16 serving for Phase 1 font and layout sweeps</td>
        </tr>
        <tr>
          <td><strong>Weights &amp; Biases</strong></td>
          <td>Training &amp; held-out eval loss, gradient norms, throughput, and GPU memory logging</td>
          <td class="num">$0.00</td>
          <td>Live monitoring of gradient spikes, held-out loss plateaus, and training schedules</td>
        </tr>
        <tr class="row-highlight">
          <td><strong>Total</strong></td>
          <td>All compute, inference, judging, and sandbox runs</td>
          <td class="num"><strong>$540.81</strong></td>
          <td></td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3 id="appendix-materials">A.7 Third-party models, datasets, and tools</h3>
  <div class="table-wrap">
    <table class="data-table compact">
      <thead>
        <tr>
          <th>Artifact</th>
          <th>Identifier</th>
          <th>Version / Pinned Revision</th>
          <th>License / Role</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Base model (trained)</td>
          <td><code>thinkingmachines/Inkling-2-Mini</code></td>
          <td>HF rev <code>fcd43a4241eb71e9f56f5f4d4bb125438cc613d9</code></td>
          <td>Target model (LoRA SFT)</td>
        </tr>
        <tr>
          <td>Auxiliary teacher</td>
          <td><code>thinkingmachines/Inkling-2-Small</code></td>
          <td>Tinker &amp; Nebius Token Factory (NVFP4)</td>
          <td>Layout sweeps &amp; ablations</td>
        </tr>
        <tr>
          <td>Judge models</td>
          <td><code>moonshotai/Kimi-K3.1-Pro</code>, <code>zai-org/GLM-5.4</code></td>
          <td>Baseten Model APIs (Dec 2026)</td>
          <td>Trajectory audit &amp; masking</td>
        </tr>
        <tr>
          <td>Phase 1 comparison</td>
          <td><code>meta/muse-glimmer-30b</code></td>
          <td>HF rev <code>1297fd7dfeac4598948a5d15886968435c81c2b7</code></td>
          <td>Initial readback baseline</td>
        </tr>
        <tr>
          <td>Training task pool</td>
          <td><code>ibragim-bad/SWE-rebench-V2.1-harbor</code></td>
          <td>HF commit <code>0e0ee91c</code> (Python-only, Verified repos removed)</td>
          <td>CC-BY-4.0 (10,329 pool)</td>
        </tr>
        <tr>
          <td>Eval benchmark</td>
          <td><code>princeton-nlp/SWE-bench_Verified</code></td>
          <td>HF rev <code>c104f840cc67f8b6eec6f759ebc8b2693d585d4a</code></td>
          <td>MIT (50 held-out tasks, 3 seeds)</td>
        </tr>
        <tr>
          <td>Training framework</td>
          <td><code>whitecircle/halo</code></td>
          <td>Base <code>bbf58212</code>; <code>halo:hopper-1.3.0</code> &amp; <code>vllm-0.34.0rc1.dev1133-1.3.1</code></td>
          <td>Apache-2.0</td>
        </tr>
        <tr>
          <td>Harness &amp; grader</td>
          <td><code>mini-swe-agent</code>, <code>swebench</code>, <code>swe-rex</code></td>
          <td><code>2.4.6</code>, <code>5.0.2</code>, <code>1.4.0</code></td>
          <td>MIT</td>
        </tr>
        <tr>
          <td>Font</td>
          <td>DejaVu Sans Mono</td>
          <td>v2.37</td>
          <td>Bitstream Vera / Arev</td>
        </tr>
      </tbody>
    </table>
  </div>
</section>
"""


# =============================================================================
# MAIN HTML ASSEMBLY (USER PROSE KEPT 100% VERBATIM FROM draft.txt)
# =============================================================================
def build_html(anim_payload: dict[str, Any]) -> str:
    title_x = fmt_slot(DATA['title_compaction_x'], 'TBD')
    max_comp = fmt_slot(DATA['headline_max_compression'], 'TBD')
    avg_comp = fmt_slot(DATA['headline_avg_compression'], 'TBD')
    glyph_comp = fmt_slot(DATA['glyph_compression'], 'compression numbers')
    datagen_est = fmt_slot(DATA['datagen_est_compression'], 'TBD')
    final_stats = html.escape(str(DATA['final_dataset_stats']))
    avg_rows = html.escape(str(DATA['final_avg_rows_per_task']))
    skills_note = fmt_slot(DATA['skills_image_trend_note'], 'idk who started that trend')

    page_title = (
        f'Model API providers hate them: with this simple trick you will compact {DATA["title_compaction_x"]}× less often'
    )
    anim_json = json.dumps(anim_payload, separators=(',', ':'))

    css = """
:root {
  --bg: #fcfcfb;
  --surface: #ffffff;
  --surface-subtle: #f6f7f9;
  --ink: #17191c;
  --ink-muted: #57606a;
  --border: #e5e7eb;
  --border-strong: #d0d7de;
  --blue: #194bd7;
  --blue-soft: #eef3ff;
  --red: #cd1414;
  --purple: #781ea0;
  --purple-bg: #ece0f6;
  --header-bg: #3c3c3c;
  --tbd-bg: #fff6d6;
  --tbd-border: #e0b422;
  --tbd-ink: #7a5800;
  --serif: 'Newsreader', 'Source Serif 4', Georgia, 'Times New Roman', serif;
  --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  --mono: 'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

* { box-sizing: border-box; }

html {
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 16.5px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
  scroll-behavior: smooth;
}

body {
  margin: 0;
  padding: 0 20px 96px;
}

.article {
  max-width: 760px;
  margin: 0 auto;
}

/* Header */
.post-header {
  padding: 64px 0 32px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 36px;
}

.post-kicker {
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--blue);
  margin-bottom: 14px;
}

h1.post-title {
  font-family: var(--serif);
  font-size: clamp(2rem, 4.2vw, 2.7rem);
  font-weight: 600;
  line-height: 1.18;
  letter-spacing: -0.015em;
  margin: 0 0 20px;
  color: var(--ink);
}

.post-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  font-size: 0.9rem;
  color: var(--ink-muted);
}

.post-meta a {
  color: var(--ink);
  text-decoration: none;
  border-bottom: 1px solid var(--border-strong);
}

.post-meta a:hover {
  color: var(--blue);
  border-bottom-color: var(--blue);
}

/* Headings & prose */
h2 {
  font-family: var(--serif);
  font-size: 1.65rem;
  font-weight: 600;
  line-height: 1.28;
  margin: 52px 0 16px;
  padding-top: 8px;
  color: var(--ink);
}

h3 {
  font-family: var(--serif);
  font-size: 1.2rem;
  font-weight: 600;
  line-height: 1.35;
  margin: 34px 0 12px;
  color: var(--ink);
}

p {
  margin: 0 0 18px;
}

ul, ol {
  margin: 0 0 20px;
  padding-left: 24px;
}

li {
  margin-bottom: 6px;
}

a {
  color: var(--blue);
  text-decoration: none;
  border-bottom: 1px solid rgba(25, 75, 215, 0.28);
}

a:hover {
  border-bottom-color: var(--blue);
}

code {
  font-family: var(--mono);
  font-size: 0.85em;
  background: var(--surface-subtle);
  padding: 2px 5px;
  border-radius: 4px;
  border: 1px solid var(--border);
}

pre {
  background: #16181d;
  color: #e6edf3;
  padding: 15px 17px;
  border-radius: 8px;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 0.8rem;
  line-height: 1.55;
  margin: 16px 0 22px;
}

pre code {
  background: transparent;
  border: none;
  padding: 0;
  color: inherit;
  font-size: inherit;
}

.tbd {
  display: inline-block;
  font-family: var(--mono);
  font-size: 0.83em;
  font-weight: 600;
  background: var(--tbd-bg);
  color: var(--tbd-ink);
  border: 1px solid var(--tbd-border);
  border-radius: 4px;
  padding: 0 5px;
  line-height: 1.45;
  vertical-align: baseline;
}

.val {
  font-weight: 600;
}

/* Figures — strictly same width as text column */
.figure {
  width: 100%;
  max-width: 100%;
  margin: 26px 0 30px;
}

figcaption {
  font-size: 0.85rem;
  line-height: 1.55;
  color: var(--ink-muted);
  margin-top: 9px;
}

figcaption strong {
  color: var(--ink);
}

/* Tables */
.table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  margin: 12px 0;
}

.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
  line-height: 1.45;
}

.data-table.compact {
  font-size: 0.8rem;
}

.data-table th,
.data-table td {
  padding: 8px 9px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}

.data-table thead th {
  background: var(--surface-subtle);
  font-weight: 600;
  color: var(--ink);
  border-bottom: 1px solid var(--border-strong);
  white-space: nowrap;
}

.data-table tbody tr:last-child td {
  border-bottom: none;
}

.data-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.data-table .seeds-col {
  white-space: nowrap;
  min-width: 84px;
}

.data-table tr.row-highlight td {
  background: var(--blue-soft);
  font-weight: 600;
}

.center-table th,
.center-table td {
  text-align: center;
  white-space: nowrap;
  padding: 8px 7px;
}

.kv-table td:first-child {
  font-weight: 600;
  width: 185px;
  color: var(--ink);
}

/* SVG charts */
.chart-svg {
  width: 100%;
  height: auto;
  display: block;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}

.svg-legend { font-family: var(--sans); font-size: 12px; fill: var(--ink); font-weight: 500; }
.svg-axis { font-family: var(--mono); font-size: 10.5px; fill: var(--ink-muted); }
.svg-axis-title { font-family: var(--sans); font-size: 11px; fill: var(--ink-muted); font-weight: 600; }
.svg-cat { font-family: var(--mono); font-size: 11px; fill: var(--ink); font-weight: 600; }
.svg-ratio { font-family: var(--sans); font-size: 10.5px; fill: var(--blue); font-weight: 600; }
.svg-val-ink { font-family: var(--mono); font-size: 10px; fill: var(--blue); font-weight: 700; }
.svg-val-muted { font-family: var(--mono); font-size: 10px; fill: #475569; font-weight: 600; }
.svg-val-light { font-family: var(--mono); font-size: 10px; fill: #94a3b8; font-weight: 600; }
.svg-label { font-family: var(--sans); font-size: 11.5px; fill: var(--ink); }
.svg-label-bold { font-family: var(--sans); font-size: 11.5px; fill: var(--blue); font-weight: 700; }

/* Auto-looping animation cards (strictly <= 760px, zero interaction) */
.anim-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.anim-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

.anim-title-row {
  display: flex;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
}

.anim-kicker {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--blue);
  background: var(--blue-soft);
  padding: 2px 8px;
  border-radius: 999px;
}

.anim-stage-label {
  font-family: var(--mono);
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--ink);
}

.canvas-wrap {
  width: 100%;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #ffffff;
  overflow: hidden;
  line-height: 0;
}

#render-canvas, #w8-canvas {
  width: 100%;
  height: auto;
  display: block;
}

/* References & Citation */
.ref-list {
  font-size: 0.89rem;
  line-height: 1.62;
  color: var(--ink-muted);
  padding-left: 22px;
}

.ref-list li {
  margin-bottom: 8px;
}

.ref-list em {
  color: var(--ink);
}

.citation-box {
  margin-top: 22px;
}

.citation-label {
  font-size: 0.76rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-muted);
  margin-bottom: 6px;
}

.team-lead {
  font-size: 0.82rem;
  color: var(--ink-muted);
  margin-top: -10px;
}

/* Appendix */
.appendix {
  margin-top: 64px;
  padding-top: 28px;
  border-top: 2px solid var(--border-strong);
}

.appendix h2 {
  margin-top: 0;
}

@media (max-width: 680px) {
  .kv-table td:first-child {
    width: auto;
  }
}
"""

    js = f"""
(function () {{
  // =========================================================================
  // ANIMATION 1: TRUE CONTINUOUS PHYSICS/KEYFRAME CANVAS (non-interactive)
  // =========================================================================
  var DATA = {anim_json};
  var canvas = document.getElementById('render-canvas');
  var ctx = canvas.getContext('2d');
  var rLabelEl = document.getElementById('render-stage-label');

  var W = 722, H = 336;
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);

  var MONO = "'JetBrains Mono', 'DejaVu Sans Mono', ui-monospace, Menlo, monospace";

  function clamp(x, a, b) {{ return x < a ? a : (x > b ? b : x); }}
  function lerp(a, b, t) {{ return a + (b - a) * t; }}
  function easeInOut(t) {{
    t = clamp(t, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }}
  function easeOutBack(t) {{
    t = clamp(t, 0, 1);
    var c1 = 1.70158, c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }}
  function seg(t, a, b) {{ return clamp((t - a) / (b - a), 0, 1); }}

  // Measure monospace char width accurately at a reference size (proportional scaling).
  ctx.font = '600 100px ' + MONO;
  var CHAR_RATIO = ctx.measureText('M').width / 100;

  // Layout parameters for each visual state:
  // State 0 (raw indented code) & State 1 (left-shifted + [N:K] markers)
  var FS0 = 12.2, CW0 = FS0 * CHAR_RATIO, LH0 = 20.5;
  var X0_RAW = 44;
  var Y0_RAW = (H - DATA.nLines * LH0) / 2 + 2;

  // State 2 (collapsed continuous 60-char rows, single column centered)
  var FS2 = 11.4, CW2 = FS2 * CHAR_RATIO, LH2 = 22;
  var COL_W2 = DATA.colChars * CW2;
  var X2 = (W - COL_W2) / 2;
  var Y2 = (H - DATA.nRows * LH2) / 2;

  // State 3 (2-column multi-column stitch block)
  var FS3 = 9.0, CW3 = FS3 * CHAR_RATIO, LH3 = 16.5;
  var COL_W3 = DATA.colChars * CW3;
  var GUTTER3 = 20;
  var BLOCK_W3 = 2 * COL_W3 + GUTTER3;
  var X3 = (W - BLOCK_W3) / 2;
  var Y3 = (H - DATA.perCol * LH3) / 2 - 4;

  // Timeline (seconds, auto-looping: 1.5x slower overall, 2x longer for final 2-column stage)
  // 0.0  - 2.0  Hold raw code
  // 2.0  - 4.7  Act 1: indents collapse, text glides left, blue [N:K] pop in, tab -> purple escape
  // 4.7  - 6.2  Hold shifted + bracketed
  // 6.2  - 9.8  Act 2: newlines vanish — chunks fly into 60-char stream + header appears + red fills grow
  // 9.8  - 11.5 Hold single-column packed stream
  // 11.5 - 15.9 Act 3 (2x): scale & reflow into 2 side-by-side columns + vertical rule
  // 15.9 - 20.7 Hold final stitch block (2x)
  // 20.7 - 21.7 Gentle fade-out reset
  var TOTAL_S = 21.7;

  var rStageNames = [
    '1 / 4 · Raw indented Python code',
    '2 / 4 · Indentation collapses leftward, blue [N:K] markers pop in',
    '3 / 4 · Lines flow into 60-char rows + red short-row fill',
    '4 / 4 · Multi-column stitch block'
  ];

  function drawRenderFrame(sec) {{
    var stageIdx = sec < 2.0 ? 0 : (sec < 6.2 ? 1 : (sec < 11.5 ? 2 : 3));
    if (rLabelEl.dataset.idx !== String(stageIdx)) {{
      rLabelEl.dataset.idx = String(stageIdx);
      rLabelEl.textContent = rStageNames[stageIdx];
    }}

    var pShift = easeInOut(seg(sec, 2.0, 4.7));     // raw -> left-shifted + markers
    var pPack  = easeInOut(seg(sec, 6.2, 9.8));     // shifted -> 60-char continuous rows
    var pRed   = easeInOut(seg(sec, 8.6, 10.1));    // red short-row fill wipe
    var pCol   = easeInOut(seg(sec, 11.5, 15.9));   // 1-col -> 2-col stitch block (2x)
    var pDone  = easeInOut(seg(sec, 15.2, 16.4));   // final footer label fade-in
    var fadeOut = 1 - easeInOut(seg(sec, 20.7, 21.7));
    var fadeIn  = easeInOut(seg(sec, 0.0, 0.45));
    var masterAlpha = fadeIn * fadeOut;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    ctx.save();
    ctx.globalAlpha = masterAlpha;

    // Subtle raw line-number gutter in Act 0 (fades out as [N:K] markers pop in)
    var gutterAlpha = (1 - pShift) * 0.7;
    if (gutterAlpha > 0.01) {{
      ctx.save();
      ctx.globalAlpha = masterAlpha * gutterAlpha;
      ctx.font = '400 ' + FS0 + 'px ' + MONO;
      ctx.fillStyle = '#94a3b8';
      ctx.textBaseline = 'top';
      for (var ln = 0; ln < DATA.nLines; ln++) {{
        var numStr = String(ln + 1).padStart(2, ' ');
        ctx.fillText(numStr, X0_RAW - 28, Y0_RAW + ln * LH0 + 2);
      }}
      ctx.restore();
    }}

    // Subtle indent dot guides in Act 0 that shrink & fade out during Act 1
    var dotAlpha = (1 - pShift) * 0.55;
    if (dotAlpha > 0.01) {{
      ctx.save();
      ctx.globalAlpha = masterAlpha * dotAlpha;
      ctx.fillStyle = '#cbd5e1';
      for (var ig = 0; ig < DATA.indentGuides.length; ig++) {{
        var gItem = DATA.indentGuides[ig];
        var gy = Y0_RAW + gItem.line * LH0 + LH0 * 0.48;
        var visSpaces = gItem.indent * (1 - pShift);
        for (var sp = 0; sp < Math.floor(visSpaces); sp++) {{
          ctx.beginPath();
          ctx.arc(X0_RAW + (sp + 0.5) * CW0, gy, 1.35, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
      ctx.restore();
    }}

    // Subtle frame box for packed stream (Act 2) morphing smoothly into 2-col stitch page (Act 3)
    var frameAlpha = easeInOut(seg(sec, 7.1, 8.6));
    if (frameAlpha > 0.01) {{
      var padX = lerp(12, 10, pCol);
      var padY = lerp(10, 10, pCol);
      var fx = lerp(X2 - padX, X3 - padX, pCol);
      var fy = lerp(Y2 - padY, Y3 - padY, pCol);
      var fw = lerp(COL_W2 + padX * 2, BLOCK_W3 + padX * 2, pCol);
      var fh = lerp(DATA.nRows * LH2 + padY * 2, DATA.perCol * LH3 + padY * 2, pCol);

      ctx.save();
      ctx.globalAlpha = masterAlpha * frameAlpha;
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#d0d7de';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(fx, fy, fw, fh, 5);
      ctx.fill();
      ctx.stroke();

      // Thin gray column divider rule in Act 3
      if (pCol > 0.25) {{
        var ruleT = easeInOut((pCol - 0.25) / 0.75);
        var rx = X3 + COL_W3 + GUTTER3 / 2;
        var ry1 = Y3 - 2;
        var ry2 = ry1 + (DATA.perCol * LH3 + 2) * ruleT;
        ctx.strokeStyle = '#a0a0a0';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(rx, ry1);
        ctx.lineTo(rx, ry2);
        ctx.stroke();
      }}
      ctx.restore();
    }}

    // Current interpolated font size & char advance
    var fs = lerp(lerp(FS0, FS2, pPack), FS3, pCol);
    var cw = fs * CHAR_RATIO;
    var lh = lerp(lerp(LH0, LH2, pPack), LH3, pCol);

    // Draw red short-row fills
    if (pRed > 0.01) {{
      ctx.save();
      ctx.globalAlpha = masterAlpha * pRed;
      ctx.fillStyle = '#cd1414';
      for (var rf = 0; rf < DATA.redFills.length; rf++) {{
        var fill = DATA.redFills[rf];
        var x2s = X2 + fill.startCol * CW2;
        var y2s = Y2 + fill.packRow * LH2;
        var x3s = X3 + fill.colIdx * (COL_W3 + GUTTER3) + fill.startCol * CW3;
        var y3s = Y3 + fill.colRow * LH3;
        var rfx = lerp(x2s, x3s, pCol) + 1;
        var rfy = lerp(y2s, y3s, pCol) + 2;
        var fullW = (fill.endCol - fill.startCol) * cw - 2;
        ctx.fillRect(rfx, rfy, Math.max(2, fullW * pRed), lh - 5);
      }}
      ctx.restore();
    }}

    // Draw every run smoothly interpolated across Act 0 -> Act 1 -> Act 2 -> Act 3
    ctx.textBaseline = 'top';
    for (var i = 0; i < DATA.runs.length; i++) {{
      var run = DATA.runs[i];
      var x0 = X0_RAW + run.rawCol * CW0;
      var y0 = Y0_RAW + run.line * LH0;
      var x1 = X0_RAW + run.shiftCol * CW0;
      var y1 = y0;
      var x2 = X2 + run.packCol * CW2;
      var y2 = Y2 + run.packRow * LH2;
      var x3 = X3 + run.colIdx * (COL_W3 + GUTTER3) + run.packCol * CW3;
      var y3 = Y3 + run.colRow * LH3;

      var x, y, alpha = 1, scale = 1;

      if (run.role === 'header') {{
        var pHdr = easeInOut(seg(sec, 6.0, 7.3));
        if (pHdr <= 0.01) continue;
        x = lerp(x2, x3, pCol);
        y = lerp(y2 - 14 * (1 - pHdr), y3, pCol);
        alpha = pHdr;
      }} else if (run.role === 'marker') {{
        var mDelay = 2.2 + run.line * 0.11;
        var pPop = seg(sec, mDelay, mDelay + 0.65);
        if (pPop <= 0.01) continue;
        scale = easeOutBack(pPop);
        alpha = clamp(pPop * 2.2, 0, 1);
        x = lerp(lerp(x1, x2, pPack), x3, pCol);
        y = lerp(lerp(y1, y2, pPack), y3, pCol);
      }} else {{
        var lDelay = 2.0 + run.line * 0.06;
        var lShift = easeInOut(seg(sec, lDelay, lDelay + 1.55));
        var px01 = lerp(x0, x1, lShift);
        var py01 = y0;
        var pLinePack = easeInOut(seg(sec, 6.2 + run.packRow * 0.12, 8.7 + run.packRow * 0.12));
        var px12 = lerp(px01, x2, pLinePack);
        var py12 = lerp(py01, y2, pLinePack);
        x = lerp(px12, x3, pCol);
        y = lerp(py12, y3, pCol);
      }}

      var runW = run.text.length * cw;
      ctx.save();
      ctx.globalAlpha = masterAlpha * alpha;

      if (scale !== 1) {{
        var cx = x + runW / 2;
        var cy = y + lh / 2;
        ctx.translate(cx, cy);
        ctx.scale(scale, scale);
        ctx.translate(-cx, -cy);
      }}

      if (run.role === 'header') {{
        ctx.fillStyle = '#3c3c3c';
        ctx.fillRect(x, y + 1, runW, lh - 2);
        ctx.fillStyle = '#ffffff';
        ctx.font = '600 ' + fs.toFixed(2) + 'px ' + MONO;
        ctx.fillText(run.text, x, y + 2);
      }} else if (run.role === 'marker') {{
        ctx.fillStyle = '#194bd7';
        ctx.font = '700 ' + fs.toFixed(2) + 'px ' + MONO;
        ctx.fillText(run.text, x, y + 2);
      }} else if (run.role === 'escape') {{
        var pEsc = easeInOut(seg(sec, 2.7, 3.8));
        if (pEsc < 0.5) {{
          ctx.fillStyle = '#94a3b8';
          ctx.font = '400 ' + fs.toFixed(2) + 'px ' + MONO;
          ctx.fillText('→', x, y + 2);
        }} else {{
          ctx.fillStyle = '#ece0f6';
          ctx.fillRect(x, y + 1, runW, lh - 2);
          ctx.fillStyle = '#781ea0';
          ctx.font = '600 ' + fs.toFixed(2) + 'px ' + MONO;
          ctx.fillText(run.text, x, y + 2);
        }}
      }} else {{
        ctx.fillStyle = '#17191c';
        ctx.font = '400 ' + fs.toFixed(2) + 'px ' + MONO;
        ctx.fillText(run.text, x, y + 2);
      }}
      ctx.restore();
    }}

    if (pDone > 0.05) {{
      ctx.save();
      ctx.globalAlpha = masterAlpha * pDone * 0.85;
      ctx.fillStyle = '#57606a';
      ctx.font = '600 11px ' + MONO;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText('14 indented lines  →  8 packed 60-char rows  →  2-column stitch block', W / 2, H - 14);
      ctx.restore();
    }}

    ctx.restore();
  }}

  // =========================================================================
  // ANIMATION 2: MINIMALIST CONTINUOUS W=8 CANVAS (non-interactive)
  // =========================================================================
  var wCanvas = document.getElementById('w8-canvas');
  var wCtx = wCanvas.getContext('2d');
  var wLabelEl = document.getElementById('w8-stage-label');

  var WW = 722, WH = 224;
  wCanvas.width = WW * dpr;
  wCanvas.height = WH * dpr;
  wCtx.scale(dpr, dpr);

  // Timeline (seconds, auto-looping, calm pacing)
  // 0.0  - 4.4  Turns 1..8 appear one by one in text
  // 4.4  - 5.3  Hold 8 turns + highlight oldest 7
  // 5.3  - 7.5  Fold 1: T1..T7 squeeze leftward into image tiles, T8 glides left, SFT Row 1 appears
  // 7.5  - 8.6  Hold compacted state
  // 8.6  - 12.2 Turns 9..15 appear one by one on frozen image prefix
  // 12.2 - 13.0 Hold 8 text turns (T8..T15) + highlight T8..T14
  // 13.0 - 15.2 Fold 2: T8..T14 squeeze leftward into image tiles, T15 glides left, SFT Row 2 appears
  // 15.2 - 16.2 Hold
  // 16.2 - 18.4 Turns 16..19 appear + SFT Row 3 appears
  // 18.4 - 20.8 Hold
  // 20.8 - 21.8 Gentle fade-out reset
  var W_TOTAL = 21.8;

  var wStageNames = [
    '1 / 4 · Turns 1–8 generate as text',
    '2 / 4 · T1–T7 fold to images, T8 stays text',
    '3 / 4 · Turns 9–15 generate on image prefix',
    '4 / 4 · T8–T14 fold to images → repeats'
  ];

  var SYS_X = 18, SYS_W = 58, TRACK_Y = 38, BLOCK_H = 52;
  var TXT_W = 56, IMG_W = 16, GAP = 5;

  function drawMiniPage(c, x, y, w, h, label, alpha) {{
    c.save();
    c.globalAlpha = alpha;
    c.fillStyle = '#ffffff';
    c.strokeStyle = '#194bd7';
    c.lineWidth = 1.4;
    c.beginPath();
    c.roundRect(x, y, w, h, 3);
    c.fill();
    c.stroke();

    // Dark-gray mini header bar + tiny stitch stripes inside
    c.fillStyle = '#3c3c3c';
    c.fillRect(x + 2.5, y + 4, w - 5, 3);
    c.fillStyle = '#194bd7';
    c.fillRect(x + 2.5, y + 10, (w - 5) * 0.45, 2);
    c.fillStyle = '#64748b';
    c.fillRect(x + 2.5 + (w - 5) * 0.5, y + 10, (w - 5) * 0.5, 2);
    c.fillStyle = '#94a3b8';
    c.fillRect(x + 2.5, y + 15, (w - 5) * 0.7, 2);
    c.fillStyle = '#cd1414';
    c.fillRect(x + 2.5 + (w - 5) * 0.74, y + 15, (w - 5) * 0.26, 2);
    c.fillStyle = '#94a3b8';
    c.fillRect(x + 2.5, y + 20, w - 5, 2);

    c.fillStyle = '#194bd7';
    c.font = '700 8.5px ' + MONO;
    c.textAlign = 'center';
    c.textBaseline = 'bottom';
    c.fillText(label, x + w / 2, y + h - 4);
    c.restore();
  }}

  function drawW8Frame(sec) {{
    var wIdx = sec < 5.3 ? 0 : (sec < 8.6 ? 1 : (sec < 13.0 ? 2 : 3));
    if (wLabelEl.dataset.idx !== String(wIdx)) {{
      wLabelEl.dataset.idx = String(wIdx);
      wLabelEl.textContent = wStageNames[wIdx];
    }}

    var fold1 = easeInOut(seg(sec, 5.3, 7.5));
    var fold2 = easeInOut(seg(sec, 13.0, 15.2));
    var fadeIn = easeInOut(seg(sec, 0.0, 0.4));
    var fadeOut = 1 - easeInOut(seg(sec, 20.8, 21.8));
    var masterAlpha = fadeIn * fadeOut;

    wCtx.clearRect(0, 0, WW, WH);
    wCtx.fillStyle = '#ffffff';
    wCtx.fillRect(0, 0, WW, WH);

    wCtx.save();
    wCtx.globalAlpha = masterAlpha;

    // Subtle track label
    wCtx.fillStyle = '#64748b';
    wCtx.font = '600 10px ' + MONO;
    wCtx.textAlign = 'left';
    wCtx.textBaseline = 'top';
    wCtx.fillText('MODEL CONTEXT', SYS_X, 14);

    // Fixed System + Issue block
    wCtx.fillStyle = '#e2e8f0';
    wCtx.strokeStyle = '#cbd5e1';
    wCtx.lineWidth = 1;
    wCtx.beginPath();
    wCtx.roundRect(SYS_X, TRACK_Y, SYS_W, BLOCK_H, 5);
    wCtx.fill();
    wCtx.stroke();
    wCtx.fillStyle = '#334155';
    wCtx.font = '600 9.5px ' + MONO;
    wCtx.textAlign = 'center';
    wCtx.textBaseline = 'middle';
    wCtx.fillText('Sys +', SYS_X + SYS_W / 2, TRACK_Y + BLOCK_H / 2 - 6);
    wCtx.fillText('Issue', SYS_X + SYS_W / 2, TRACK_Y + BLOCK_H / 2 + 7);

    // Compute live position & width of each turn 1..19 sequentially so every turn glides smoothly
    var cursorX = SYS_X + SYS_W + GAP + 2;
    var fold1StartX = cursorX, fold1EndX = cursorX;
    var fold2StartX = 0, fold2EndX = 0;

    for (var turn = 1; turn <= 19; turn++) {{
      // Appearance time for each turn
      var appearAt;
      if (turn <= 8) {{
        appearAt = 0.25 + (turn - 1) * 0.48;
      }} else if (turn <= 15) {{
        appearAt = 8.6 + (turn - 9) * 0.48;
      }} else {{
        appearAt = 16.2 + (turn - 16) * 0.5;
      }}
      var pAppear = seg(sec, appearAt, appearAt + 0.42);
      if (pAppear <= 0.01) continue;
      var sc = easeOutBack(pAppear);
      var al = clamp(pAppear * 2.4, 0, 1);

      var pImg = 0;
      if (turn <= 7) pImg = fold1;
      else if (turn <= 14) pImg = fold2;

      var curW = lerp(TXT_W, IMG_W, pImg);
      var curGap = lerp(GAP, 3, pImg);
      var bx = cursorX;

      if (turn === 1) fold1StartX = bx;
      if (turn === 7) fold1EndX = bx + curW;
      if (turn === 8) fold2StartX = bx;
      if (turn === 14) fold2EndX = bx + curW;

      var isCarried = (turn === 8 && fold1 > 0.5 && fold2 < 0.5) || (turn === 15 && fold2 > 0.5);

      wCtx.save();
      if (sc !== 1) {{
        var cx = bx + curW / 2;
        var cy = TRACK_Y + BLOCK_H / 2;
        wCtx.translate(cx, cy);
        wCtx.scale(sc, sc);
        wCtx.translate(-cx, -cy);
      }}

      if (pImg > 0.55) {{
        var imgA = (pImg - 0.55) / 0.45;
        drawMiniPage(wCtx, bx, TRACK_Y, curW, BLOCK_H, String(turn), masterAlpha * al * imgA);
      }}
      if (pImg < 0.75) {{
        var txtA = 1 - clamp((pImg - 0.35) / 0.4, 0, 1);
        wCtx.save();
        wCtx.globalAlpha = masterAlpha * al * txtA;
        wCtx.fillStyle = isCarried ? '#fef3c7' : '#dbeafe';
        wCtx.strokeStyle = isCarried ? '#d97706' : '#93c5fd';
        wCtx.lineWidth = 1.2;
        if (isCarried) wCtx.setLineDash([3, 2]);
        wCtx.beginPath();
        wCtx.roundRect(bx, TRACK_Y, curW, BLOCK_H, 5);
        wCtx.fill();
        wCtx.stroke();
        wCtx.setLineDash([]);

        wCtx.fillStyle = isCarried ? '#92400e' : '#1e3a8a';
        wCtx.font = '600 10.5px ' + MONO;
        wCtx.textAlign = 'center';
        wCtx.textBaseline = 'middle';
        wCtx.fillText('T' + turn, bx + curW / 2, TRACK_Y + BLOCK_H / 2 - (isCarried ? 6 : 0));
        if (isCarried) {{
          wCtx.font = '600 8.5px ' + MONO;
          wCtx.fillText('w=0', bx + curW / 2, TRACK_Y + BLOCK_H / 2 + 8);
        }}
        wCtx.restore();
      }}
      wCtx.restore();

      cursorX += curW + curGap;
    }}

    // Subtle folding bracket right before Fold 1 and Fold 2
    function drawFoldHint(x1, x2, alpha, text) {{
      if (alpha <= 0.01) return;
      wCtx.save();
      wCtx.globalAlpha = masterAlpha * alpha;
      wCtx.strokeStyle = '#194bd7';
      wCtx.lineWidth = 1.2;
      var by = TRACK_Y + BLOCK_H + 6;
      wCtx.beginPath();
      wCtx.moveTo(x1, by);
      wCtx.lineTo(x1, by + 5);
      wCtx.lineTo(x2, by + 5);
      wCtx.lineTo(x2, by);
      wCtx.stroke();
      wCtx.fillStyle = '#194bd7';
      wCtx.font = '600 9.5px ' + MONO;
      wCtx.textAlign = 'center';
      wCtx.textBaseline = 'top';
      wCtx.fillText(text, (x1 + x2) / 2, by + 8);
      wCtx.restore();
    }}
    var hint1 = easeInOut(seg(sec, 4.3, 4.7)) * (1 - easeInOut(seg(sec, 5.4, 6.0)));
    drawFoldHint(fold1StartX, fold1EndX, hint1, 'pack oldest 7 into images');
    var hint2 = easeInOut(seg(sec, 12.1, 12.5)) * (1 - easeInOut(seg(sec, 13.1, 13.7)));
    drawFoldHint(fold2StartX, fold2EndX, hint2, 'pack T8–T14 into images');

    // Clean SFT rows tray below
    var trayY = 128;
    wCtx.fillStyle = '#64748b';
    wCtx.font = '600 10px ' + MONO;
    wCtx.textAlign = 'left';
    wCtx.textBaseline = 'top';
    wCtx.fillText('SFT SAMPLES EMITTED', SYS_X, trayY);

    var sftRows = [
      {{ label: 'Row 1 · T1–T8', showAt: 5.5, activeUntil: 13.0 }},
      {{ label: 'Row 2 · T9–T15', showAt: 13.2, activeUntil: 17.5 }},
      {{ label: 'Row 3 · T16–T22', showAt: 17.6, activeUntil: 99 }}
    ];
    var pillX = SYS_X;
    var pillY = trayY + 18;
    for (var sr = 0; sr < sftRows.length; sr++) {{
      var item = sftRows[sr];
      var ps = easeInOut(seg(sec, item.showAt, item.showAt + 0.55));
      if (ps <= 0.01) continue;
      var active = sec < item.activeUntil;
      wCtx.save();
      wCtx.globalAlpha = masterAlpha * ps;
      var pw = 148, ph = 28;
      var py = pillY - (1 - ps) * 10;
      wCtx.fillStyle = active ? '#eef3ff' : '#f6f7f9';
      wCtx.strokeStyle = active ? '#194bd7' : '#d0d7de';
      wCtx.lineWidth = 1.2;
      wCtx.beginPath();
      wCtx.roundRect(pillX, py, pw, ph, 5);
      wCtx.fill();
      wCtx.stroke();
      wCtx.fillStyle = active ? '#194bd7' : '#57606a';
      wCtx.font = '600 10.5px ' + MONO;
      wCtx.textAlign = 'center';
      wCtx.textBaseline = 'middle';
      wCtx.fillText(item.label, pillX + pw / 2, py + ph / 2);
      wCtx.restore();
      pillX += pw + 10;
    }}

    // Minimalist bottom legend
    var legY = WH - 22;
    var legItems = [
      {{ fill: '#e2e8f0', stroke: '#cbd5e1', dash: false, txt: 'Sys + Issue' }},
      {{ fill: '#dbeafe', stroke: '#93c5fd', dash: false, txt: 'Text turn' }},
      {{ fill: '#fef3c7', stroke: '#d97706', dash: true,  txt: 'Carried (w=0)' }},
      {{ fill: '#ffffff', stroke: '#194bd7', dash: false, txt: 'Stitch image turn' }}
    ];
    var lx = SYS_X;
    wCtx.font = '500 10.5px ' + MONO;
    wCtx.textAlign = 'left';
    wCtx.textBaseline = 'middle';
    for (var li = 0; li < legItems.length; li++) {{
      var it = legItems[li];
      wCtx.save();
      wCtx.fillStyle = it.fill;
      wCtx.strokeStyle = it.stroke;
      wCtx.lineWidth = 1.3;
      if (it.dash) wCtx.setLineDash([2.5, 2]);
      wCtx.beginPath();
      wCtx.roundRect(lx, legY - 5, 11, 11, 2);
      wCtx.fill();
      wCtx.stroke();
      wCtx.setLineDash([]);
      wCtx.fillStyle = '#57606a';
      wCtx.fillText(it.txt, lx + 16, legY + 0.5);
      lx += 16 + wCtx.measureText(it.txt).width + 20;
      wCtx.restore();
    }}

    wCtx.restore();
  }}

  var t0 = performance.now();
  function tick(now) {{
    var dt = (now - t0) / 1000;
    drawRenderFrame(dt % TOTAL_S);
    drawW8Frame(dt % W_TOTAL);
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(page_title)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet" />
  <style>{css}</style>
</head>
<body>
  <article class="article">
    <header class="post-header">
      <h1 class="post-title">
        Model API providers hate them: with this simple trick you will compact {title_x}× less often
      </h1>
    </header>

    <section id="motivation">
      <h2>Motivation and numbers</h2>
      <p>
        Let's start with the numbers, cause I'm proud of them: compression up to {max_comp} on longer tasks and {avg_comp} on average (measured here as the ratio of tokens at peak context length), with minimal loss on SWE tasks (39.0 vs 40.7 / 50 on <a href="https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified" target="_blank" rel="noopener">SWE-bench Verified</a>). The trick I used to get these results has been well known in the multimodal community for a while. The <a href="https://arxiv.org/abs/2510.17800" target="_blank" rel="noopener">Glyph</a> paper came out in 2025 and absolutely smoked tokenizers, achieving {glyph_comp}. After that, a couple of follow-ups refined or adapted the idea of using image tokens instead of text tokens: <a href="https://arxiv.org/abs/2510.18234" target="_blank" rel="noopener">DeepSeek-OCR</a>, <a href="https://arxiv.org/abs/2610.28612" target="_blank" rel="noopener">TraceLite</a>, and <a href="https://arxiv.org/abs/2608.08960" target="_blank" rel="noopener">CAPS</a>. This solution adapts TraceLite's approach, keeping the most recent turns as text tokens while rendering older ones as images (<a href="https://x.com/p_nawrot/status/2129972232269033906?s=20" target="_blank" rel="noopener">slowly growing cache &gt; fixed-size SSM state</a>), and CAPS's approach of &ldquo;generate on text, train on rendered images&rdquo;, which will turn out to be a no-brainer in the next sections.
      </p>
    </section>

    <section id="why-inkling">
      <h2>Why Inkling-2-Mini is the best choice here?</h2>
      <p>
        The reason for choosing <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini" target="_blank" rel="noopener">Inkling-2-Mini</a> (Mini) is not that it's a looped model (even though it's an absolute beast) or anything related to its SWE benchmark scores. The reason is pretty obvious once we look at the chart:
      </p>
      {build_vision_tokens_svg()}
      <p>
        Mini produces around 1.5× fewer vision tokens compared to Qwen3.5 and does pretty strong OCR, which is almost all we need to compress well with images.
      </p>
    </section>

    <section id="rendering">
      <h2>W8 - simple layout for rendering</h2>
      {build_render_animation_html()}
      <p>The rendering algorithm here is pretty simple:</p>
      <ol>
        <li>Put a <code>[N:K]</code> marker at the start of each line, where <code>N</code> is the line number and <code>K</code> is the number of indent spaces.</li>
        <li>Collapse all lines into one stream and wrap every 60 characters.</li>
        <li>Render the block.</li>
        <li>Cut it horizontally and pack it into multiple columns.</li>
      </ol>
      <p>
        I omitted a few nuances, like escaping characters the font doesn't support and coloring the brackets so they aren't confused with Python slices. I tried several layouts (smaller fonts, tighter line spacing, different markers, different color schemes), and the one above turned out to work best for Mini. If you're curious about those experiments, check the <a href="#appendix-layouts">appendix</a>.
      </p>
      {build_render_config_card_html()}
    </section>

    <section id="data-gen">
      <h2>Data gen</h2>
      <p>
        The initial plan was to run <a href="https://huggingface.co/thinkingmachines/Inkling-2-Small" target="_blank" rel="noopener">Inkling-2-Small</a> (Small) on rendered images, cause it already got pretty good compression compared to text Mini. However, when I ran Mini on the unrendered text from the W8 pipeline (stopping before step 3), it still solved tasks very well, and rendering those conversations gave decent compression ({datagen_est}). Early training runs with this approach confirmed that you don't actually need assistant traces generated on rendered images (as already shown in the CAPS paper). I thought self-distillation was a much more interesting approach than distilling from a bigger model (and I definitely wasn't low on credits), plus the data has a better chance of staying on-policy (though that's debatable, cause Small is from the same family and would see the exact same rendered image context). The training data comes from <a href="https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1" target="_blank" rel="noopener">SWE-rebench-V2.1</a>, filtered to Python repos that do NOT appear in SWE-bench Verified.
      </p>
    </section>

    <section id="training">
      <h2>Training</h2>
      <p>
        The first run was awful: worse compression than estimated ({datagen_est} → 1.51×), a couple of gradient blowups, pretty standard stuff. To understand why that happened, we first need to see why a single task produces multiple SFT samples.
      </p>
      {build_w8_animation_html()}
      <p>
        As you can see, inference folds context every 8 turns, so each solved task produces more than one SFT row. To be exact, in the final run I had {final_stats}, which averages {avg_rows} SFT samples per task instead of 1 in standard training. That explains the awful first run, which shuffled rows randomly without keeping all rows from the same task in one batch. A follow-up run fixed that, and we can immediately see a huge improvement:
      </p>
      {build_shuffled_vs_grouped_html()}
      <p>
        I ran plenty of ablations: different training schedules, weighting based on big models' judgment (Kimi K3.1 Pro, Gemini Neon, GLM 5.4), more data, and different packing algorithms. None of these turned out to work better than the first fixed run (Grouped SFT), which already got closer to the theoretical compression rate (1.78× vs 2.34×). To improve compression further, I would first tackle tasks designed for better reading (the model made almost 2× more calls than its teacher), longer training (let's be serious, this fine-tune is tiny), and RL on top of SFT. Here are the final evaluation results:
      </p>
      {build_final_results_html()}
      <p>
        Even though compression looks pretty cool, there are also some downsides of this method. As you can see, the best model does 62% more calls and uses 55% more completion tokens than the baseline, which unfortunately means more money spent. Inference is also slower, which is expected, cause we need to prefill almost every token we decoded. Nevertheless, I expect that improvements mentioned above should help with excessive calling.
      </p>
    </section>

    <section id="final-remarks">
      <h2>Final remarks, another motivation</h2>
      <p>
        I hope this post got you excited enough to read the Glyph paper yourself or dive deeper into the multimodal space! The first time I thought about doing image-based context compression for this competition was when I remembered people using images for skills (<a href="https://arxiv.org/abs/2611.26296" target="_blank" rel="noopener">{skills_note}</a>). In hindsight, it's pretty obvious this was my subject. I believe Glyph-like work is the first step toward end-to-end multimodal models, which are my holy grail. To be clear, a separate encoder for each modality connected to an LLM backbone with a separate VQ-VAE decoder for each modality again is not what I mean. I believe end-to-end multimodal will be achieved through single-modality processing: <a href="https://qwen.ai/blog?id=qwen-svg" target="_blank" rel="noopener">&ldquo;everything is code&rdquo;</a> for LLM, or <a href="https://arxiv.org/abs/2611.22820" target="_blank" rel="noopener">&ldquo;everything is an image&rdquo;</a> for diffusion. Okay, I think that's enough of my yapping for today.
      </p>
    </section>

    <section id="authors">
      <h2>Authors + thank you</h2>
      <p>
        Thank you for making it this far! Thank you to White Circle for creating such a great competition, it was really fun! I believe we should have many more competitions like this in the future, where there is no leaderboard and creativity is the biggest lever. If you don't believe me about the creativity part, go check out the other participants' blogs :)
      </p>
      {build_citation_html()}
    </section>

    <section id="references">
      <h2>References</h2>
      {build_references_html()}
    </section>

    {build_appendix_html()}
  </article>

  <script>{js}</script>
</body>
</html>
"""


def build_space_readme() -> str:
    return """---
title: Visual-Text Context Compression on Inkling-2-Mini
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---
"""


def main() -> None:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    anim_payload = build_render_anim_payload()
    html_text = build_html(anim_payload)
    (DIST_DIR / 'index.html').write_text(html_text, encoding='utf-8')
    (DIST_DIR / 'README.md').write_text(build_space_readme(), encoding='utf-8')
    print(
        f'Built {DIST_DIR / "index.html"} ({len(html_text):,} bytes; '
        f'{len(anim_payload["runs"])} animated stitch runs, '
        f'{len(anim_payload["redFills"])} red short-row fills)'
    )


if __name__ == '__main__':
    main()
