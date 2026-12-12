# ruff: noqa: E501
"""Export Figure 2 (stitch rendering) and Figure 3 (W=8 block schedule) as 60fps MP4s for X.

Outputs (gitignored under packages/vtc/blog/dist/):
  packages/vtc/blog/dist/fig2_rendering.mp4
  packages/vtc/blog/dist/fig3_w8_schedule.mp4

Run from repo root:
  packages/vtc/.venv/bin/python packages/vtc/blog/export_videos.py
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BLOG_DIR = Path(__file__).resolve().parent
VTC_ROOT = BLOG_DIR.parent
DIST_DIR = BLOG_DIR / 'dist'
FONTS_DIR = VTC_ROOT / 'src' / 'vtc' / 'render' / 'fonts'

if str(BLOG_DIR) not in sys.path:
    sys.path.insert(0, str(BLOG_DIR))

from build_blog import build_render_anim_payload  # noqa: E402

MONO_PATH = FONTS_DIR / 'JetBrainsMono-Regular.ttf'
SANS_PATH = Path('/System/Library/Fonts/SFNS.ttf')
if not SANS_PATH.exists():
    SANS_PATH = MONO_PATH

FPS = 60
SCALE = 2  # 2x retina


def clamp(x: float, a: float, b: float) -> float:
    return a if x < a else (b if x > b else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_in_out(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def ease_out_back(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def seg(t: float, a: float, b: float) -> float:
    return clamp((t - a) / (b - a), 0.0, 1.0)


def rgba(hex_color: str, alpha: float = 1.0) -> tuple[int, int, int, int]:
    h = hex_color.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(round(clamp(alpha, 0.0, 1.0) * 255)))


class FontCache:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def mono(self, px: float) -> ImageFont.FreeTypeFont:
        key = ('mono', max(6, round(px * 2)))  # 0.5px quantized
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(MONO_PATH), size=max(6.0, round(px * 2) / 2.0))
        return self._cache[key]

    def sans(self, px: float) -> ImageFont.FreeTypeFont:
        key = ('sans', max(6, round(px * 2)))
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(SANS_PATH), size=max(6.0, round(px * 2) / 2.0))
        return self._cache[key]


def draw_dashed_round_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: float,
    outline: tuple[int, int, int, int],
    width: int,
    dash: float = 6.0,
    gap: float = 4.0,
) -> None:
    x0, y0, x1, y1 = box
    r = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
    # Approximate perimeter with dense polyline and draw dashed segments
    pts: list[tuple[float, float]] = []
    # Top edge
    pts.extend([(x0 + r, y0), (x1 - r, y0)])
    # Top-right arc
    for k in range(1, 6):
        ang = -math.pi / 2 + (math.pi / 2) * (k / 5)
        pts.append((x1 - r + r * math.cos(ang), y0 + r + r * math.sin(ang)))
    pts.append((x1, y1 - r))
    for k in range(1, 6):
        ang = (math.pi / 2) * (k / 5)
        pts.append((x1 - r + r * math.cos(ang), y1 - r + r * math.sin(ang)))
    pts.append((x0 + r, y1))
    for k in range(1, 6):
        ang = math.pi / 2 + (math.pi / 2) * (k / 5)
        pts.append((x0 + r + r * math.cos(ang), y1 - r + r * math.sin(ang)))
    pts.append((x0, y0 + r))
    for k in range(1, 6):
        ang = math.pi + (math.pi / 2) * (k / 5)
        pts.append((x0 + r + r * math.cos(ang), y0 + r + r * math.sin(ang)))

    # Walk segments with dash pattern
    period = dash + gap
    acc = 0.0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len:
            phase = acc % period
            if phase < dash:
                step = min(dash - phase, seg_len - pos)
                t0 = pos / seg_len
                t1 = (pos + step) / seg_len
                draw.line(
                    [(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                    fill=outline,
                    width=width,
                )
            else:
                step = min(period - phase, seg_len - pos)
            pos += step
            acc += step


def draw_card_chrome(
    img: Image.Image,
    fonts: FontCache,
    kicker: str,
    stage_text: str,
    card_x: int,
    card_y: int,
    card_w: int,
    card_h: int,
    inner_x: int,
    inner_y: int,
    inner_w: int,
    inner_h: int,
) -> None:
    d = ImageDraw.Draw(img, 'RGBA')
    S = SCALE
    # Outer white card
    d.rounded_rectangle(
        [card_x, card_y, card_x + card_w, card_y + card_h],
        radius=10 * S,
        fill=rgba('#ffffff', 1.0),
        outline=rgba('#e5e7eb', 1.0),
        width=S,
    )
    # Kicker pill
    kf = fonts.sans(11.2 * S)
    kt = kicker.upper()
    kw = d.textlength(kt, font=kf)
    pill_x = inner_x
    pill_y = card_y + 15 * S
    pill_w = kw + 18 * S
    pill_h = 22 * S
    d.rounded_rectangle(
        [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
        radius=11 * S,
        fill=rgba('#eef3ff', 1.0),
    )
    d.text(
        (pill_x + pill_w / 2, pill_y + pill_h / 2),
        kt,
        font=kf,
        fill=rgba('#194bd7', 1.0),
        anchor='mm',
        stroke_width=0.4 * S,
        stroke_fill=rgba('#194bd7', 1.0),
    )
    # Stage label
    sf = fonts.mono(12.6 * S)
    d.text(
        (pill_x + pill_w + 10 * S, pill_y + pill_h / 2),
        stage_text,
        font=sf,
        fill=rgba('#17191c', 1.0),
        anchor='lm',
        stroke_width=0.35 * S,
        stroke_fill=rgba('#17191c', 1.0),
    )
    # Inner canvas border
    d.rounded_rectangle(
        [inner_x, inner_y, inner_x + inner_w, inner_y + inner_h],
        radius=8 * S,
        fill=rgba('#ffffff', 1.0),
        outline=rgba('#e5e7eb', 1.0),
        width=S,
    )


def render_video_1(out_path: Path, anim_data: dict[str, Any], fonts: FontCache) -> None:
    """Export Figure 2: continuous stitch rendering animation."""
    S = SCALE
    W_LOG, H_LOG = 722, 336
    OUTER_PAD = 12
    CARD_PAD_X = 18
    HEADER_H = 52
    CARD_PAD_B = 16

    CARD_W = W_LOG + 2 * CARD_PAD_X  # 758
    CARD_H = HEADER_H + H_LOG + CARD_PAD_B  # 404
    VID_W = (CARD_W + 2 * OUTER_PAD) * S  # 1564 (even)
    VID_H = (CARD_H + 2 * OUTER_PAD) * S  # 856 (even)

    CARD_X = OUTER_PAD * S
    CARD_Y = OUTER_PAD * S
    INNER_X = (OUTER_PAD + CARD_PAD_X) * S
    INNER_Y = (OUTER_PAD + HEADER_H) * S
    INNER_W = W_LOG * S
    INNER_H = H_LOG * S

    FS0, LH0 = 12.2, 20.5
    CW0 = fonts.mono(FS0 * S).getlength('M') / S
    X0_RAW = 44.0
    Y0_RAW = (H_LOG - anim_data['nLines'] * LH0) / 2 + 2

    FS2, LH2 = 11.4, 22.0
    CW2 = fonts.mono(FS2 * S).getlength('M') / S
    COL_W2 = anim_data['colChars'] * CW2
    X2 = (W_LOG - COL_W2) / 2
    Y2 = (H_LOG - anim_data['nRows'] * LH2) / 2

    FS3, LH3 = 9.0, 16.5
    CW3 = fonts.mono(FS3 * S).getlength('M') / S
    COL_W3 = anim_data['colChars'] * CW3
    GUTTER3 = 20.0
    BLOCK_W3 = 2 * COL_W3 + GUTTER3
    X3 = (W_LOG - BLOCK_W3) / 2
    Y3 = (H_LOG - anim_data['perCol'] * LH3) / 2 - 4

    TOTAL_S = 21.7
    stage_names = [
        '1 / 4 · Raw indented Python code',
        '2 / 4 · Indentation collapses leftward, blue [N:K] markers pop in',
        '3 / 4 · Lines flow into 60-char rows + red short-row fill',
        '4 / 4 · Multi-column stitch block',
    ]

    n_frames = round(TOTAL_S * FPS)
    cmd = [
        'ffmpeg',
        '-y',
        '-f',
        'rawvideo',
        '-vcodec',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-s',
        f'{VID_W}x{VID_H}',
        '-r',
        str(FPS),
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-profile:v',
        'high',
        '-level',
        '4.1',
        '-pix_fmt',
        'yuv420p',
        '-crf',
        '16',
        '-movflags',
        '+faststart',
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    for f_idx in range(n_frames):
        sec = f_idx / FPS
        stage_idx = 0 if sec < 2.0 else (1 if sec < 6.2 else (2 if sec < 11.5 else 3))

        p_shift = ease_in_out(seg(sec, 2.0, 4.7))
        p_pack = ease_in_out(seg(sec, 6.2, 9.8))
        p_red = ease_in_out(seg(sec, 8.6, 10.1))
        p_col = ease_in_out(seg(sec, 11.5, 15.9))
        p_done = ease_in_out(seg(sec, 15.2, 16.4))
        fade_out = 1.0 - ease_in_out(seg(sec, 20.7, 21.7))
        fade_in = ease_in_out(seg(sec, 0.0, 0.45))
        master_alpha = fade_in * fade_out

        img = Image.new('RGBA', (VID_W, VID_H), rgba('#fcfcfb', 1.0))
        draw_card_chrome(
            img,
            fonts,
            'Rendering',
            stage_names[stage_idx],
            CARD_X,
            CARD_Y,
            CARD_W * S,
            CARD_H * S,
            INNER_X,
            INNER_Y,
            INNER_W,
            INNER_H,
        )

        # Draw inner canvas on an RGBA overlay for crisp alpha compositing
        layer = Image.new('RGBA', (INNER_W, INNER_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer, 'RGBA')

        # 1. Raw line-number gutter
        gutter_a = (1.0 - p_shift) * 0.7 * master_alpha
        if gutter_a > 0.01:
            f0 = fonts.mono(FS0 * S)
            for ln in range(anim_data['nLines']):
                num_str = f'{ln + 1:2d}'
                d.text(
                    ((X0_RAW - 28) * S, (Y0_RAW + ln * LH0 + 2) * S),
                    num_str,
                    font=f0,
                    fill=rgba('#94a3b8', gutter_a),
                    anchor='la',
                )

        # 2. Indent dot guides
        dot_a = (1.0 - p_shift) * 0.55 * master_alpha
        if dot_a > 0.01:
            c_dot = rgba('#cbd5e1', dot_a)
            for g_item in anim_data['indentGuides']:
                gy = (Y0_RAW + g_item['line'] * LH0 + LH0 * 0.48) * S
                vis_spaces = int(math.floor(g_item['indent'] * (1.0 - p_shift)))
                r = 1.35 * S
                for sp in range(vis_spaces):
                    gx = (X0_RAW + (sp + 0.5) * CW0) * S
                    d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=c_dot)

        # 3. Frame box for packed stream morphing into 2-col stitch page
        frame_a = ease_in_out(seg(sec, 7.1, 8.6)) * master_alpha
        if frame_a > 0.01:
            pad_x = lerp(12.0, 10.0, p_col)
            pad_y = 10.0
            fx = lerp(X2 - pad_x, X3 - pad_x, p_col) * S
            fy = lerp(Y2 - pad_y, Y3 - pad_y, p_col) * S
            fw = lerp(COL_W2 + pad_x * 2, BLOCK_W3 + pad_x * 2, p_col) * S
            fh = lerp(anim_data['nRows'] * LH2 + pad_y * 2, anim_data['perCol'] * LH3 + pad_y * 2, p_col) * S
            d.rounded_rectangle(
                [fx, fy, fx + fw, fy + fh],
                radius=5 * S,
                fill=rgba('#ffffff', frame_a),
                outline=rgba('#d0d7de', frame_a),
                width=S,
            )
            if p_col > 0.25:
                rule_t = ease_in_out((p_col - 0.25) / 0.75)
                rx = (X3 + COL_W3 + GUTTER3 / 2) * S
                ry1 = (Y3 - 2) * S
                ry2 = ry1 + (anim_data['perCol'] * LH3 + 2) * rule_t * S
                d.line([(rx, ry1), (rx, ry2)], fill=rgba('#a0a0a0', frame_a), width=S)

        fs = lerp(lerp(FS0, FS2, p_pack), FS3, p_col)
        lh = lerp(lerp(LH0, LH2, p_pack), LH3, p_col)
        f_cur = fonts.mono(fs * S)
        cw = f_cur.getlength('M') / S

        # 4. Red short-row fills
        if p_red > 0.01:
            c_red = rgba('#cd1414', master_alpha * p_red)
            for fill in anim_data['redFills']:
                x2s = X2 + fill['startCol'] * CW2
                y2s = Y2 + fill['packRow'] * LH2
                x3s = X3 + fill['colIdx'] * (COL_W3 + GUTTER3) + fill['startCol'] * CW3
                y3s = Y3 + fill['colRow'] * LH3
                rfx = (lerp(x2s, x3s, p_col) + 1.5) * S
                rfy = (lerp(y2s, y3s, p_col) + 2) * S
                full_w = (fill['endCol'] - fill['startCol']) * cw - 2.5
                rw = max(2.0, full_w * p_red) * S
                d.rectangle([rfx, rfy, rfx + rw, rfy + (lh - 5) * S], fill=c_red)

        # 5. Runs
        for run in anim_data['runs']:
            x0 = X0_RAW + run['rawCol'] * CW0
            y0 = Y0_RAW + run['line'] * LH0
            x1 = X0_RAW + run['shiftCol'] * CW0
            y1 = y0
            x2 = X2 + run['packCol'] * CW2
            y2 = Y2 + run['packRow'] * LH2
            x3 = X3 + run['colIdx'] * (COL_W3 + GUTTER3) + run['packCol'] * CW3
            y3 = Y3 + run['colRow'] * LH3

            role = run['role']
            alpha = 1.0
            scale_r = 1.0
            if role == 'header':
                p_hdr = ease_in_out(seg(sec, 6.0, 7.3))
                if p_hdr <= 0.01:
                    continue
                x = lerp(x2, x3, p_col)
                y = lerp(y2 - 14 * (1 - p_hdr), y3, p_col)
                alpha = p_hdr
            elif role == 'marker':
                m_delay = 2.2 + run['line'] * 0.11
                p_pop = seg(sec, m_delay, m_delay + 0.65)
                if p_pop <= 0.01:
                    continue
                scale_r = ease_out_back(p_pop)
                alpha = clamp(p_pop * 2.2, 0.0, 1.0)
                p_line_pack = ease_in_out(seg(sec, 6.2 + run['packRow'] * 0.12, 8.7 + run['packRow'] * 0.12))
                x = lerp(lerp(x1, x2, p_line_pack), x3, p_col)
                y = lerp(lerp(y1, y2, p_line_pack), y3, p_col)
            else:
                l_delay = 2.0 + run['line'] * 0.06
                l_shift = ease_in_out(seg(sec, l_delay, l_delay + 1.55))
                px01 = lerp(x0, x1, l_shift)
                py01 = y0
                p_line_pack = ease_in_out(seg(sec, 6.2 + run['packRow'] * 0.12, 8.7 + run['packRow'] * 0.12))
                px12 = lerp(px01, x2, p_line_pack)
                py12 = lerp(py01, y2, p_line_pack)
                x = lerp(px12, x3, p_col)
                y = lerp(py12, y3, p_col)

            a_tot = master_alpha * alpha
            if a_tot <= 0.01:
                continue

            run_w = len(run['text']) * cw
            sx = x * S
            if abs(scale_r - 1.0) > 0.01:
                f_draw = fonts.mono(max(4.0, fs * scale_r) * S)
                cx = (x + run_w / 2) * S
                cy = (y + lh / 2) * S
                d.text(
                    (cx, cy),
                    run['text'],
                    font=f_draw,
                    fill=rgba('#194bd7', a_tot),
                    anchor='mm',
                    stroke_width=0.45 * S,
                    stroke_fill=rgba('#194bd7', a_tot),
                )
                continue

            if role == 'header':
                d.rectangle([sx, (y + 1) * S, (x + run_w) * S, (y + lh - 2) * S], fill=rgba('#3c3c3c', a_tot))
                d.text(
                    (sx, (y + 2) * S),
                    run['text'],
                    font=f_cur,
                    fill=rgba('#ffffff', a_tot),
                    anchor='la',
                    stroke_width=0.25 * S,
                    stroke_fill=rgba('#ffffff', a_tot),
                )
            elif role == 'marker':
                d.text(
                    (sx, (y + 2) * S),
                    run['text'],
                    font=f_cur,
                    fill=rgba('#194bd7', a_tot),
                    anchor='la',
                    stroke_width=0.35 * S,
                    stroke_fill=rgba('#194bd7', a_tot),
                )
            elif role == 'escape':
                p_esc = ease_in_out(seg(sec, 2.7, 3.8))
                if p_esc < 0.5:
                    d.text((sx, (y + 2) * S), '→', font=f_cur, fill=rgba('#94a3b8', a_tot), anchor='la')
                else:
                    d.rectangle([sx, (y + 1) * S, (x + run_w) * S, (y + lh - 2) * S], fill=rgba('#ece0f6', a_tot))
                    d.text(
                        (sx, (y + 2) * S),
                        run['text'],
                        font=f_cur,
                        fill=rgba('#781ea0', a_tot),
                        anchor='la',
                        stroke_width=0.25 * S,
                        stroke_fill=rgba('#781ea0', a_tot),
                    )
            else:
                d.text((sx, (y + 2) * S), run['text'], font=f_cur, fill=rgba('#17191c', a_tot), anchor='la')

        # 6. Final caption inside canvas
        if p_done > 0.05:
            f_done = fonts.mono(11.0 * S)
            d.text(
                (W_LOG / 2 * S, (H_LOG - 14) * S),
                '14 indented lines  →  8 packed 60-char rows  →  2-column stitch block',
                font=f_done,
                fill=rgba('#57606a', master_alpha * p_done * 0.85),
                anchor='mb',
                stroke_width=0.25 * S,
                stroke_fill=rgba('#57606a', master_alpha * p_done * 0.85),
            )

        img.alpha_composite(layer, (INNER_X, INNER_Y))
        # Re-stroke inner border cleanly on top
        d_top = ImageDraw.Draw(img, 'RGBA')
        d_top.rounded_rectangle(
            [INNER_X, INNER_Y, INNER_X + INNER_W, INNER_Y + INNER_H],
            radius=8 * S,
            outline=rgba('#e5e7eb', 1.0),
            width=S,
        )
        proc.stdin.write(img.convert('RGB').tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed for {out_path} with rc={rc}')
    print(f'Wrote {out_path} ({VID_W}x{VID_H}, {n_frames} frames @ {FPS}fps, {out_path.stat().st_size:,} bytes)')


def render_video_2(out_path: Path, fonts: FontCache) -> None:
    """Export Figure 3: minimalist W=8 block schedule animation."""
    S = SCALE
    WW, WH = 722, 224
    OUTER_PAD = 18
    CARD_PAD_X = 18
    HEADER_H = 52
    CARD_PAD_B = 16

    CARD_W = WW + 2 * CARD_PAD_X  # 758
    CARD_H = HEADER_H + WH + CARD_PAD_B  # 292
    VID_W = (CARD_W + 2 * OUTER_PAD) * S  # 1588 (even)
    VID_H = (CARD_H + 2 * OUTER_PAD) * S  # 656 (even; aspect 2.42:1)

    CARD_X = OUTER_PAD * S
    CARD_Y = OUTER_PAD * S
    INNER_X = (OUTER_PAD + CARD_PAD_X) * S
    INNER_Y = (OUTER_PAD + HEADER_H) * S
    INNER_W = WW * S
    INNER_H = WH * S

    W_TOTAL = 21.8
    w_stage_names = [
        '1 / 4 · Turns 1–8 generate as text',
        '2 / 4 · T1–T7 fold to images, T8 stays text',
        '3 / 4 · Turns 9–15 generate on image prefix',
        '4 / 4 · T8–T14 fold to images → repeats',
    ]

    SYS_X, SYS_W, TRACK_Y, BLOCK_H = 18.0, 58.0, 38.0, 52.0
    TXT_W, IMG_W, GAP = 56.0, 16.0, 5.0

    n_frames = round(W_TOTAL * FPS)
    cmd = [
        'ffmpeg',
        '-y',
        '-f',
        'rawvideo',
        '-vcodec',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-s',
        f'{VID_W}x{VID_H}',
        '-r',
        str(FPS),
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-profile:v',
        'high',
        '-level',
        '4.1',
        '-pix_fmt',
        'yuv420p',
        '-crf',
        '16',
        '-movflags',
        '+faststart',
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    f_lbl = fonts.mono(10.0 * S)
    f_sys = fonts.mono(9.5 * S)
    f_turn = fonts.mono(10.5 * S)
    f_w0 = fonts.mono(8.5 * S)
    f_mini = fonts.mono(8.5 * S)
    f_hint = fonts.mono(9.5 * S)
    f_pill = fonts.mono(10.5 * S)
    f_leg = fonts.mono(10.5 * S)

    def draw_mini_page(
        d: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float, label: str, alpha: float
    ) -> None:
        if alpha <= 0.01:
            return
        d.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            radius=3 * S,
            fill=rgba('#ffffff', alpha),
            outline=rgba('#194bd7', alpha),
            width=max(1, round(1.4 * S)),
        )
        d.rectangle([(x + 2.5) * S, (y + 4) * S, (x + w - 2.5) * S, (y + 7) * S], fill=rgba('#3c3c3c', alpha))
        iw = w - 5
        d.rectangle([(x + 2.5) * S, (y + 10) * S, (x + 2.5 + iw * 0.45) * S, (y + 12) * S], fill=rgba('#194bd7', alpha))
        d.rectangle([(x + 2.5 + iw * 0.5) * S, (y + 10) * S, (x + 2.5 + iw) * S, (y + 12) * S], fill=rgba('#64748b', alpha))
        d.rectangle([(x + 2.5) * S, (y + 15) * S, (x + 2.5 + iw * 0.7) * S, (y + 17) * S], fill=rgba('#94a3b8', alpha))
        d.rectangle([(x + 2.5 + iw * 0.74) * S, (y + 15) * S, (x + 2.5 + iw) * S, (y + 17) * S], fill=rgba('#cd1414', alpha))
        d.rectangle([(x + 2.5) * S, (y + 20) * S, (x + 2.5 + iw) * S, (y + 22) * S], fill=rgba('#94a3b8', alpha))
        d.text(
            ((x + w / 2) * S, (y + h - 4) * S),
            label,
            font=f_mini,
            fill=rgba('#194bd7', alpha),
            anchor='mb',
            stroke_width=0.35 * S,
            stroke_fill=rgba('#194bd7', alpha),
        )

    for f_idx in range(n_frames):
        sec = f_idx / FPS
        w_idx = 0 if sec < 5.3 else (1 if sec < 8.6 else (2 if sec < 13.0 else 3))

        fold1 = ease_in_out(seg(sec, 5.3, 7.5))
        fold2 = ease_in_out(seg(sec, 13.0, 15.2))
        fade_in = ease_in_out(seg(sec, 0.0, 0.4))
        fade_out = 1.0 - ease_in_out(seg(sec, 20.8, 21.8))
        master_alpha = fade_in * fade_out

        img = Image.new('RGBA', (VID_W, VID_H), rgba('#fcfcfb', 1.0))
        draw_card_chrome(
            img,
            fonts,
            'Block Schedule (W = 8)',
            w_stage_names[w_idx],
            CARD_X,
            CARD_Y,
            CARD_W * S,
            CARD_H * S,
            INNER_X,
            INNER_Y,
            INNER_W,
            INNER_H,
        )

        layer = Image.new('RGBA', (INNER_W, INNER_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer, 'RGBA')

        # Track label
        d.text(
            (SYS_X * S, 14 * S),
            'MODEL CONTEXT',
            font=f_lbl,
            fill=rgba('#64748b', master_alpha),
            anchor='lt',
            stroke_width=0.25 * S,
            stroke_fill=rgba('#64748b', master_alpha),
        )

        # Fixed Sys + Issue
        d.rounded_rectangle(
            [SYS_X * S, TRACK_Y * S, (SYS_X + SYS_W) * S, (TRACK_Y + BLOCK_H) * S],
            radius=5 * S,
            fill=rgba('#e2e8f0', master_alpha),
            outline=rgba('#cbd5e1', master_alpha),
            width=S,
        )
        d.text(
            ((SYS_X + SYS_W / 2) * S, (TRACK_Y + BLOCK_H / 2 - 6) * S),
            'Sys +',
            font=f_sys,
            fill=rgba('#334155', master_alpha),
            anchor='mm',
            stroke_width=0.25 * S,
            stroke_fill=rgba('#334155', master_alpha),
        )
        d.text(
            ((SYS_X + SYS_W / 2) * S, (TRACK_Y + BLOCK_H / 2 + 7) * S),
            'Issue',
            font=f_sys,
            fill=rgba('#334155', master_alpha),
            anchor='mm',
            stroke_width=0.25 * S,
            stroke_fill=rgba('#334155', master_alpha),
        )

        cursor_x = SYS_X + SYS_W + GAP + 2
        fold1_start_x = cursor_x
        fold1_end_x = cursor_x
        fold2_start_x = 0.0
        fold2_end_x = 0.0

        for turn in range(1, 20):
            if turn <= 8:
                appear_at = 0.25 + (turn - 1) * 0.48
            elif turn <= 15:
                appear_at = 8.6 + (turn - 9) * 0.48
            else:
                appear_at = 16.2 + (turn - 16) * 0.5
            p_appear = seg(sec, appear_at, appear_at + 0.42)
            if p_appear <= 0.01:
                continue
            sc = ease_out_back(p_appear)
            al = clamp(p_appear * 2.4, 0.0, 1.0)

            p_img = fold1 if turn <= 7 else (fold2 if turn <= 14 else 0.0)
            cur_w = lerp(TXT_W, IMG_W, p_img)
            cur_gap = lerp(GAP, 3.0, p_img)
            bx = cursor_x

            if turn == 1:
                fold1_start_x = bx
            if turn == 7:
                fold1_end_x = bx + cur_w
            if turn == 8:
                fold2_start_x = bx
            if turn == 14:
                fold2_end_x = bx + cur_w

            is_carried = (turn == 8 and fold1 > 0.5 and fold2 < 0.5) or (turn == 15 and fold2 > 0.5)

            # Scale around center for pop-in
            cx = bx + cur_w / 2
            cy = TRACK_Y + BLOCK_H / 2
            dw = cur_w * sc
            dh = BLOCK_H * sc
            dx0 = cx - dw / 2
            dy0 = cy - dh / 2

            if p_img > 0.55:
                img_a = (p_img - 0.55) / 0.45
                draw_mini_page(d, dx0, dy0, dw, dh, str(turn), master_alpha * al * img_a)

            if p_img < 0.75:
                txt_a = 1.0 - clamp((p_img - 0.35) / 0.4, 0.0, 1.0)
                a_box = master_alpha * al * txt_a
                if a_box > 0.01:
                    fill_hex = '#fef3c7' if is_carried else '#dbeafe'
                    stroke_hex = '#d97706' if is_carried else '#93c5fd'
                    ink_hex = '#92400e' if is_carried else '#1e3a8a'
                    box = (dx0 * S, dy0 * S, (dx0 + dw) * S, (dy0 + dh) * S)
                    d.rounded_rectangle(
                        box,
                        radius=5 * S,
                        fill=rgba(fill_hex, a_box),
                        outline=None if is_carried else rgba(stroke_hex, a_box),
                        width=max(1, round(1.2 * S)),
                    )
                    if is_carried:
                        draw_dashed_round_rect(
                            d,
                            box,
                            5 * S,
                            rgba(stroke_hex, a_box),
                            max(1, round(1.2 * S)),
                            dash=3 * S,
                            gap=2 * S,
                        )
                    d.text(
                        (cx * S, (cy - (6 if is_carried else 0)) * S),
                        f'T{turn}',
                        font=f_turn,
                        fill=rgba(ink_hex, a_box),
                        anchor='mm',
                        stroke_width=0.3 * S,
                        stroke_fill=rgba(ink_hex, a_box),
                    )
                    if is_carried:
                        d.text(
                            (cx * S, (cy + 8) * S),
                            'w=0',
                            font=f_w0,
                            fill=rgba(ink_hex, a_box),
                            anchor='mm',
                            stroke_width=0.25 * S,
                            stroke_fill=rgba(ink_hex, a_box),
                        )

            cursor_x += cur_w + cur_gap

        # Folding hints
        def draw_fold_hint(x1: float, x2: float, alpha: float, text: str) -> None:
            a = master_alpha * alpha
            if a <= 0.01:
                return
            by = TRACK_Y + BLOCK_H + 6
            c = rgba('#194bd7', a)
            w_l = max(1, round(1.2 * S))
            d.line([(x1 * S, by * S), (x1 * S, (by + 5) * S), (x2 * S, (by + 5) * S), (x2 * S, by * S)], fill=c, width=w_l)
            d.text(
                ((x1 + x2) / 2 * S, (by + 8) * S),
                text,
                font=f_hint,
                fill=c,
                anchor='mt',
                stroke_width=0.25 * S,
                stroke_fill=c,
            )

        hint1 = ease_in_out(seg(sec, 4.3, 4.7)) * (1.0 - ease_in_out(seg(sec, 5.4, 6.0)))
        draw_fold_hint(fold1_start_x, fold1_end_x, hint1, 'pack oldest 7 into images')
        hint2 = ease_in_out(seg(sec, 12.1, 12.5)) * (1.0 - ease_in_out(seg(sec, 13.1, 13.7)))
        draw_fold_hint(fold2_start_x, fold2_end_x, hint2, 'pack T8–T14 into images')

        # SFT rows tray
        tray_y = 128.0
        d.text(
            (SYS_X * S, tray_y * S),
            'SFT SAMPLES EMITTED',
            font=f_lbl,
            fill=rgba('#64748b', master_alpha),
            anchor='lt',
            stroke_width=0.25 * S,
            stroke_fill=rgba('#64748b', master_alpha),
        )
        sft_rows = [
            ('Row 1 · T1–T8', 5.5, 13.0),
            ('Row 2 · T9–T15', 13.2, 17.5),
            ('Row 3 · T16–T19', 17.6, 99.0),
        ]
        pill_x = SYS_X
        pill_y = tray_y + 18.0
        pw, ph = 148.0, 28.0
        for label, show_at, active_until in sft_rows:
            ps = ease_in_out(seg(sec, show_at, show_at + 0.55))
            if ps <= 0.01:
                continue
            active = sec < active_until
            a_p = master_alpha * ps
            py = pill_y - (1.0 - ps) * 10.0
            d.rounded_rectangle(
                [pill_x * S, py * S, (pill_x + pw) * S, (py + ph) * S],
                radius=5 * S,
                fill=rgba('#eef3ff' if active else '#f6f7f9', a_p),
                outline=rgba('#194bd7' if active else '#d0d7de', a_p),
                width=max(1, round(1.2 * S)),
            )
            d.text(
                ((pill_x + pw / 2) * S, (py + ph / 2) * S),
                label,
                font=f_pill,
                fill=rgba('#194bd7' if active else '#57606a', a_p),
                anchor='mm',
                stroke_width=0.3 * S,
                stroke_fill=rgba('#194bd7' if active else '#57606a', a_p),
            )
            pill_x += pw + 10.0

        # Bottom legend
        leg_y = WH - 22.0
        leg_items = [
            ('#e2e8f0', '#cbd5e1', False, 'Sys + Issue'),
            ('#dbeafe', '#93c5fd', False, 'Text turn'),
            ('#fef3c7', '#d97706', True, 'Carried (w=0)'),
            ('#ffffff', '#194bd7', False, 'Stitch image turn'),
        ]
        lx = SYS_X
        for fill_hex, stroke_hex, dash, txt in leg_items:
            box = (lx * S, (leg_y - 5.5) * S, (lx + 11) * S, (leg_y + 5.5) * S)
            d.rounded_rectangle(
                box,
                radius=2 * S,
                fill=rgba(fill_hex, master_alpha),
                outline=None if dash else rgba(stroke_hex, master_alpha),
                width=max(1, round(1.3 * S)),
            )
            if dash:
                draw_dashed_round_rect(
                    d,
                    box,
                    2 * S,
                    rgba(stroke_hex, master_alpha),
                    max(1, round(1.3 * S)),
                    dash=2.5 * S,
                    gap=2 * S,
                )
            d.text(
                ((lx + 16) * S, (leg_y + 0.5) * S),
                txt,
                font=f_leg,
                fill=rgba('#57606a', master_alpha),
                anchor='lm',
            )
            lx += 16 + d.textlength(txt, font=f_leg) / S + 20

        img.alpha_composite(layer, (INNER_X, INNER_Y))
        d_top = ImageDraw.Draw(img, 'RGBA')
        d_top.rounded_rectangle(
            [INNER_X, INNER_Y, INNER_X + INNER_W, INNER_Y + INNER_H],
            radius=8 * S,
            outline=rgba('#e5e7eb', 1.0),
            width=S,
        )
        proc.stdin.write(img.convert('RGB').tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed for {out_path} with rc={rc}')
    print(f'Wrote {out_path} ({VID_W}x{VID_H}, {n_frames} frames @ {FPS}fps, {out_path.stat().st_size:,} bytes)')


def main() -> None:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    fonts = FontCache()
    anim_data = build_render_anim_payload()
    render_video_1(DIST_DIR / 'fig2_rendering.mp4', anim_data, fonts)
    render_video_2(DIST_DIR / 'fig3_w8_schedule.mp4', fonts)


if __name__ == '__main__':
    main()
