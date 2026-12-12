#!/usr/bin/env python3
"""Deterministic SVG visual generator for rtx3090-videogen-lab.

Reads `benchmarks/results.json` (single source of truth) and generates:
  - assets/hero-banner.svg
  - assets/dashboard/badge-*.svg (6 unified telemetry cards)
  - assets/dashboard/chart-minimax-h3.svg
  - assets/dashboard/chart-wan22-acceleration.svg
  - assets/dashboard/chart-imagegen-3090.svg
  - assets/dashboard/chart-vram-pareto.svg

Usage:
    python scripts/make-charts.py
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "benchmarks" / "results.json"
ASSETS = ROOT / "assets"
DASH = ASSETS / "dashboard"

# Unified Obsidian + Amber/Teal hardware-telemetry ramp (4px grid, rx=8)
BG_HERO = "#090A0D"
BG = "#0C0D12"
SURFACE = "#13151C"
SURFACE_HI = "#191C26"
TRACK = "#1F2330"
STROKE = "#2B3040"
STROKE_HI = "#7C3D12"

TEXT = "#F4F1EC"
SUB = "#C7C2BA"
MUTED = "#8D887E"
DIM = "#646058"

ACCENT = "#F97316"
ACCENT_HI = "#FB923C"
ACCENT_PAIR = "#9A3412"
TEAL = "#14B8A6"
TEAL_DIM = "#115E59"

NEUTRAL_A = "#878279"
NEUTRAL_B = "#46443F"

STYLE = """  <style>
    .s { font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }
    .m { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  </style>"""


def esc(v: object) -> str:
    return html.escape(str(v))


def fmt_num(v: float | int, decimals: int | None = None) -> str:
    if decimals is not None:
        return f"{v:,.{decimals}f}"
    if isinstance(v, int) or float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.2f}" if abs(v) < 10 else f"{v:,.1f}"


def svg_head(w: int, h: int, title: str, desc: str, bg: str = BG) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(desc)}">
  <title>{esc(title)}</title>
  <desc>{esc(desc)}</desc>
{STYLE}
  <rect width="{w}" height="{h}" rx="8" fill="{bg}"/>
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="7.5" fill="none" stroke="{STROKE}" stroke-width="1"/>"""


def load_dashboard_spec() -> dict:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if "dashboard" not in data:
        raise KeyError("benchmarks/results.json is missing top-level 'dashboard' block")
    return data["dashboard"]


def make_hero(spec: dict) -> None:
    h = spec["hero"]
    W, H = 1200, 340
    out = [
        svg_head(W, H, h["title"], h["aria"], bg=BG_HERO),
        """  <defs>
    <pattern id="dotgrid" width="16" height="16" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="#33261A" fill-opacity="0.65"/>
    </pattern>
  </defs>""",
        f'  <rect x="48" y="0" width="224" height="2" fill="{ACCENT}"/>',
        f'  <rect x="748" y="16" width="436" height="308" rx="6" fill="#0F1016" stroke="#252936" stroke-width="1"/>',
        '  <rect x="756" y="24" width="420" height="292" fill="url(#dotgrid)"/>',
        '  <g fill="none" stroke="#2D241C" stroke-width="1" stroke-opacity="0.7">'
        '<circle cx="966" cy="170" r="88"/>'
        '<circle cx="966" cy="170" r="124"/>'
        '<circle cx="966" cy="170" r="160" stroke-dasharray="3 5"/>'
        "</g>",
    ]

    out.append(
        f"""  <g transform="translate(48, 36)">
    <rect x="0" y="2" width="10" height="10" rx="2" fill="#431407"/>
    <rect x="14" y="2" width="10" height="10" rx="2" fill="#C2410C"/>
    <rect x="28" y="2" width="10" height="10" rx="2" fill="{ACCENT}"/>
    <rect x="42" y="2" width="10" height="10" rx="2" fill="{TEXT}"/>
    <text x="64" y="11" class="m" font-size="13" font-weight="500" fill="{SUB}">sayomiyori</text>
    <text x="148" y="11" class="m" font-size="13" fill="{DIM}">/</text>
    <text x="162" y="11" class="m" font-size="13" font-weight="500" fill="{MUTED}">RTX 3090 sm_86 video &amp; image lab</text>
  </g>"""
    )

    out.append(f'  <text x="48" y="110" class="m" font-size="38" font-weight="600" letter-spacing="-1" fill="{TEXT}">{esc(h["headline"])}</text>')
    out.append(f'  <text x="48" y="144" class="s" font-size="15.5" font-weight="400" fill="{SUB}">{esc(h["subhead"])}</text>')
    out.append(f'  <text x="48" y="170" class="m" font-size="11.5" font-weight="400" fill="{MUTED}">{esc(h["meta"])}</text>')

    cells = h["kpis"]
    cw, gap = 162, 8
    for idx, cell in enumerate(cells):
        cx = 48 + idx * (cw + gap)
        cy = 202
        is_lead = idx == 0
        is_teal = bool(cell.get("teal", False))
        b_stroke = STROKE_HI if is_lead else (TEAL_DIM if is_teal else STROKE)
        top_bar = ACCENT if is_lead else (TEAL if is_teal else None)
        out.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="88" rx="6" fill="{SURFACE}" stroke="{b_stroke}" stroke-width="1"/>')
        if top_bar:
            out.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="2" rx="1" fill="{top_bar}"/>')
        out.append(f'  <text x="{cx + 14}" y="{cy + 24}" class="m" font-size="10.2" font-weight="500" fill="{MUTED}">{esc(cell["label"])}</text>')
        out.append(
            f'  <text x="{cx + 14}" y="{cy + 54}" class="m" font-size="22.5" font-weight="600" fill="{TEXT}">'
            f'{esc(cell["value"])}<tspan font-size="11" font-weight="400" dx="5" fill="{MUTED}">{esc(cell["unit"])}</tspan></text>'
        )
        out.append(f'  <text x="{cx + 14}" y="{cy + 74}" class="m" font-size="9.6" fill="{DIM}">{esc(cell["note"])}</text>')

    out.append(f'  <text x="48" y="316" class="m" font-size="10.8" fill="{DIM}">{esc(h["footer"])}</text>')

    # Right schematic: GPU 0/2 LLM nodes + isolated GPU 1 media node + 503 GiB host stream rail
    cards = h["cards"]
    out.append('  <g transform="translate(776, 34)">')
    out.append(f'    <text x="0" y="14" class="m" font-size="10" font-weight="500" fill="{MUTED}">PCIe 4.0 ×16 · AMD EPYC 7543 · 503 GiB</text>')
    out.append(f'    <rect x="280" y="2" width="104" height="18" rx="4" fill="#1E140B" stroke="{STROKE_HI}" stroke-width="1"/>')
    out.append(f'    <text x="332" y="14" text-anchor="middle" class="m" font-size="9.2" font-weight="600" fill="{ACCENT_HI}">GPU 1 ISOLATED</text>')

    out.append(f'    <line x1="14" y1="58" x2="14" y2="218" stroke="{STROKE}" stroke-width="1.5"/>')
    out.append(f'    <text x="8" y="138" text-anchor="end" class="m" font-size="8.8" fill="{DIM}" transform="rotate(-90 8 138)">NUMA 0</text>')

    for idx, card in enumerate(cards):
        cy = 32 + idx * 72
        active = bool(card.get("active", False))
        stroke = ACCENT if active else STROKE
        dot = ACCENT_HI if active else NEUTRAL_B
        fill_box = "#161210" if active else "#111319"
        out.append(f'    <line x1="14" y1="{cy + 28}" x2="32" y2="{cy + 28}" stroke="{stroke}" stroke-width="1.5"/>')
        out.append(f'    <circle cx="14" cy="{cy + 28}" r="3" fill="{dot}"/>')
        out.append(f'    <rect x="32" y="{cy}" width="352" height="58" rx="6" fill="{fill_box}" stroke="{stroke}" stroke-width="1.2"/>')
        out.append(f'    <circle cx="48" cy="{cy + 20}" r="3.5" fill="{dot}"/>')
        out.append(f'    <text x="60" y="{cy + 24}" class="m" font-size="11.5" font-weight="600" fill="{TEXT if active else SUB}">{esc(card["slot"])}</text>')
        out.append(f'    <text x="370" y="{cy + 24}" text-anchor="end" class="m" font-size="10.5" font-weight="500" fill="{ACCENT_HI if active else MUTED}">{esc(card["headline"])}</text>')
        out.append(f'    <text x="48" y="{cy + 44}" class="m" font-size="9.8" fill="{SUB if active else DIM}">{esc(card["detail"])}</text>')

    out.append(f'    <rect x="32" y="252" width="352" height="28" rx="5" fill="#0F1719" stroke="{TEAL_DIM}" stroke-width="1" stroke-dasharray="4 3"/>')
    out.append(f'    <text x="208" y="270" text-anchor="middle" class="m" font-size="9.8" fill="{TEAL}">Pinned host-RAM encoder + async PCIe block ring (5.43 GiB peak)</text>')
    out.append("  </g>")
    out.append("</svg>")
    (ASSETS / "hero-banner.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def make_badges(spec: dict) -> None:
    DASH.mkdir(parents=True, exist_ok=True)
    for b in spec["badges"]:
        W, H = 340, 140
        tone = b.get("tone", "neutral")
        if tone == "accent":
            bar_col, border = ACCENT, STROKE_HI
        elif tone == "teal":
            bar_col, border = TEAL, TEAL_DIM
        else:
            bar_col, border = NEUTRAL_A, STROKE
        out = [
            f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(b['aria'])}">
  <title>{esc(b['title'])}</title>
  <desc>{esc(b['line1'])} · {esc(b['line2'])}</desc>
{STYLE}
  <rect width="{W}" height="{H}" rx="8" fill="{BG}"/>
  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="7.5" fill="none" stroke="{border}" stroke-width="1"/>
  <rect x="18" y="20" width="3" height="100" rx="1.5" fill="{bar_col}"/>
  <text x="36" y="62" class="m" font-size="36" font-weight="600" letter-spacing="-1" fill="{TEXT}">{esc(b['value'])}<tspan class="m" font-size="13.5" font-weight="400" letter-spacing="0" dx="7" fill="{MUTED}">{esc(b['unit'])}</tspan></text>
  <text x="36" y="88" class="s" font-size="13" font-weight="600" fill="{TEXT}">{esc(b['title'])}</text>
  <text x="36" y="109" class="m" font-size="10" fill="{SUB}">{esc(b['line1'])}</text>
  <text x="36" y="124" class="m" font-size="9.4" fill="{DIM}">{esc(b['line2'])}</text>
</svg>"""
        ]
        (DASH / b["filename"]).write_text("\n".join(out) + "\n", encoding="utf-8")


def chart_minimax(spec: dict) -> None:
    rows = spec["minimax_h3"]
    W, ROW, PAD_T, BOT = 1060, 62, 114, 54
    H = PAD_T + ROW * len(rows) + BOT
    x0, x1 = 330, 916
    vmax = float(math.ceil((max(r["wall_s"] for r in rows) + 15) / 50.0) * 50)
    px = lambda v: x0 + (x1 - x0) * (v / vmax)

    out = [
        svg_head(
            W,
            H,
            "MiniMax-H3 FL2VA (832x480, 73 frames + audio) on 1x RTX 3090",
            "End-to-end wall clock seconds for MiniMax-H3 video+audio across ComfyUI and tela configurations",
        ),
        f'  <rect x="40" y="0" width="160" height="2" fill="{ACCENT}"/>',
        f'  <text x="40" y="42" class="s" font-size="20" font-weight="600" fill="{TEXT}">MiniMax-H3 FL2VA (832×480, 73 frames + stereo audio)</text>',
        f'  <text x="40" y="64" class="m" font-size="11.2" fill="{MUTED}">wall clock seconds on GPU 1 (lower is better) · 25 steps · euler · cfg=1.0 · INT8-ConvRot · amber = fastest, teal = 5.43 GiB streaming</text>',
    ]

    for tick in range(0, int(vmax) + 1, 50):
        x = px(tick)
        out.append(f'  <line x1="{x:.1f}" y1="{PAD_T - 12}" x2="{x:.1f}" y2="{H - BOT}" stroke="{TRACK}" stroke-width="1"/>')
        out.append(f'  <text x="{x:.1f}" y="{H - BOT + 22}" text-anchor="middle" class="m" font-size="10.5" fill="{DIM}">{tick}s</text>')

    for i, r in enumerate(rows):
        y = PAD_T + i * ROW
        tone = r.get("tone", "neutral")
        is_hi = tone in ("accent", "teal")
        bar_col = ACCENT if tone == "accent" else (TEAL if tone == "teal" else NEUTRAL_A)
        stroke_col = STROKE_HI if tone == "accent" else (TEAL_DIM if tone == "teal" else None)

        if is_hi:
            out.append(f'  <rect x="24" y="{y - 2}" width="{W - 48}" height="{ROW - 8}" rx="6" fill="{SURFACE}" stroke="{stroke_col}" stroke-width="1"/>')

        out.append(f'  <text x="{x0 - 16}" y="{y + 21}" text-anchor="end" class="s" font-size="13" font-weight="{600 if is_hi else 500}" fill="{TEXT}">{esc(r["label"])}</text>')
        out.append(f'  <text x="{x0 - 16}" y="{y + 38}" text-anchor="end" class="m" font-size="9.8" fill="{MUTED if is_hi else DIM}">{esc(r["detail"])}</text>')

        bw = max(px(r["wall_s"]) - x0, 4.0)
        out.append(f'  <rect x="{x0}" y="{y + 13}" width="{bw:.1f}" height="24" rx="4" fill="{bar_col}"/>')
        badge_txt = f"{r['wall_s']:.2f} s  ({r['speedup']} · {r['vram_gib']:.2f} GiB)"
        out.append(
            f'  <text x="{x0 + bw + 10:.1f}" y="{y + 29}" class="m" font-size="11.2" font-weight="{600 if is_hi else 500}" fill="{TEXT if is_hi else SUB}">{esc(badge_txt)}</text>'
        )

    out.append("</svg>")
    (DASH / "chart-minimax-h3.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def chart_wan22(spec: dict) -> None:
    rows = spec["wan22"]
    W, ROW, PAD_T, BOT = 1060, 58, 114, 54
    H = PAD_T + ROW * len(rows) + BOT
    x0, x1 = 338, 860
    vmax = float(math.ceil((max(r["wall_s"] for r in rows) + 20) / 50.0) * 50)
    px = lambda v: x0 + (x1 - x0) * (v / vmax)

    out = [
        svg_head(
            W,
            H,
            "Wan 2.2 Video Acceleration on 1x RTX 3090",
            "Wan 2.2 TI2V 5B and Wan 2.2 T2V A14B FP8 end-to-end times across ComfyUI, LightX2V 4-step LoRA, SageAttention, and stable-diffusion.cpp",
        ),
        f'  <rect x="40" y="0" width="160" height="2" fill="{ACCENT}"/>',
        f'  <text x="40" y="42" class="s" font-size="20" font-weight="600" fill="{TEXT}">Wan 2.2 acceleration: TI2V 5B &amp; T2V A14B MoE (832×480, 49f)</text>',
        f'  <text x="40" y="64" class="m" font-size="11.2" fill="{MUTED}">wall clock seconds (lower is better) · amber = fastest per weight class · teal = lowest VRAM</text>',
    ]

    step = 50 if vmax <= 350 else 100
    for tick in range(0, int(vmax) + 1, step):
        x = px(tick)
        out.append(f'  <line x1="{x:.1f}" y1="{PAD_T - 12}" x2="{x:.1f}" y2="{H - BOT}" stroke="{TRACK}" stroke-width="1"/>')
        out.append(f'  <text x="{x:.1f}" y="{H - BOT + 22}" text-anchor="middle" class="m" font-size="10.5" fill="{DIM}">{tick}s</text>')

    for i, r in enumerate(rows):
        y = PAD_T + i * ROW
        tone = r.get("tone", "neutral")
        is_hi = tone in ("accent", "teal")
        bar_col = ACCENT if tone == "accent" else (TEAL if tone == "teal" else NEUTRAL_A)
        stroke_col = STROKE_HI if tone == "accent" else (TEAL_DIM if tone == "teal" else None)

        if is_hi:
            out.append(f'  <rect x="24" y="{y - 2}" width="{W - 48}" height="{ROW - 8}" rx="6" fill="{SURFACE}" stroke="{stroke_col}" stroke-width="1"/>')

        out.append(f'  <text x="{x0 - 16}" y="{y + 20}" text-anchor="end" class="s" font-size="12.5" font-weight="{600 if is_hi else 500}" fill="{TEXT}">{esc(r["label"])}</text>')
        out.append(f'  <text x="{x0 - 16}" y="{y + 36}" text-anchor="end" class="m" font-size="9.6" fill="{MUTED if is_hi else DIM}">{esc(r["detail"])}</text>')

        bw = max(px(r["wall_s"]) - x0, 4.0)
        out.append(f'  <rect x="{x0}" y="{y + 12}" width="{bw:.1f}" height="22" rx="4" fill="{bar_col}"/>')
        txt = f"{r['wall_s']:.2f} s  ({r['note']})"
        out.append(
            f'  <text x="{x0 + bw + 10:.1f}" y="{y + 27}" class="m" font-size="11" font-weight="{600 if is_hi else 500}" fill="{TEXT if is_hi else SUB}">{esc(txt)}</text>'
        )

    out.append("</svg>")
    (DASH / "chart-wan22-acceleration.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def chart_imagegen(spec: dict) -> None:
    rows = spec["imagegen"]
    W, ROW, PAD_T, BOT = 1060, 56, 114, 54
    H = PAD_T + ROW * len(rows) + BOT
    x0, x1 = 330, 916
    vmax = float(math.ceil((max(r["wall_s"] for r in rows) + 2) / 5.0) * 5)
    px = lambda v: x0 + (x1 - x0) * (v / vmax)

    out = [
        svg_head(
            W,
            H,
            "1024x1024 Image Generation on RTX 3090: FLUX.2-Klein-4B & Z-Image-Turbo",
            "Cold CLI vs warm HTTP server latency across ComfyUI, SageAttention, edge-dit.cpp, and stable-diffusion.cpp",
        ),
        f'  <rect x="40" y="0" width="160" height="2" fill="{ACCENT}"/>',
        f'  <text x="40" y="42" class="s" font-size="20" font-weight="600" fill="{TEXT}">1024×1024 image gen: warm server vs cold CLI across C++ &amp; Python engines</text>',
        f'  <text x="40" y="64" class="m" font-size="11.2" fill="{MUTED}">seconds per 1024×1024 PNG (lower is better) · amber = warm daemon, neutral = cold process, teal = lowest-VRAM C++ GGUF</text>',
    ]

    step = 5 if vmax <= 25 else 10
    for tick in range(0, int(vmax) + 1, step):
        x = px(tick)
        out.append(f'  <line x1="{x:.1f}" y1="{PAD_T - 12}" x2="{x:.1f}" y2="{H - BOT}" stroke="{TRACK}" stroke-width="1"/>')
        out.append(f'  <text x="{x:.1f}" y="{H - BOT + 22}" text-anchor="middle" class="m" font-size="10.5" fill="{DIM}">{tick}s</text>')

    for i, r in enumerate(rows):
        y = PAD_T + i * ROW
        tone = r.get("tone", "neutral")
        is_hi = tone in ("accent", "teal")
        bar_col = ACCENT if tone == "accent" else (TEAL if tone == "teal" else NEUTRAL_A)
        stroke_col = STROKE_HI if tone == "accent" else (TEAL_DIM if tone == "teal" else None)

        if is_hi:
            out.append(f'  <rect x="24" y="{y - 2}" width="{W - 48}" height="{ROW - 8}" rx="6" fill="{SURFACE}" stroke="{stroke_col}" stroke-width="1"/>')

        out.append(f'  <text x="{x0 - 16}" y="{y + 19}" text-anchor="end" class="s" font-size="12.5" font-weight="{600 if is_hi else 500}" fill="{TEXT}">{esc(r["label"])}</text>')
        out.append(f'  <text x="{x0 - 16}" y="{y + 35}" text-anchor="end" class="m" font-size="9.6" fill="{MUTED if is_hi else DIM}">{esc(r["detail"])}</text>')

        bw = max(px(r["wall_s"]) - x0, 4.0)
        out.append(f'  <rect x="{x0}" y="{y + 12}" width="{bw:.1f}" height="21" rx="4" fill="{bar_col}"/>')
        txt = f"{r['wall_s']:.2f} s · {r['vram_gib']:.2f} GiB"
        out.append(
            f'  <text x="{x0 + bw + 10:.1f}" y="{y + 27}" class="m" font-size="11" font-weight="{600 if is_hi else 500}" fill="{TEXT if is_hi else SUB}">{esc(txt)}</text>'
        )

    out.append("</svg>")
    (DASH / "chart-imagegen-3090.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def chart_pareto(spec: dict) -> None:
    pts = spec["pareto"]
    W, H = 1060, 470
    x0, x1, y0, y1 = 106, 984, 114, 396
    xmax = 26.0
    ymax = float(math.ceil((max(p["wall_s"] for p in pts) + 25) / 50.0) * 50)

    px = lambda v: x0 + (x1 - x0) * (v / xmax)
    py = lambda v: y1 - (y1 - y0) * (v / ymax)

    out = [
        svg_head(
            W,
            H,
            "VRAM vs Latency Pareto Frontier on RTX 3090 (24 GiB)",
            "Peak VRAM GiB against generation time seconds showing 5.43 GiB zero-penalty host RAM streaming vs full-VRAM runs",
        ),
        f'  <rect x="40" y="0" width="160" height="2" fill="{TEAL}"/>',
        f'  <text x="40" y="42" class="s" font-size="20" font-weight="600" fill="{TEXT}">VRAM vs latency frontier: leveraging 503 GiB host RAM around 24 GiB VRAM</text>',
        f'  <text x="40" y="64" class="m" font-size="11.2" fill="{MUTED}">X = peak VRAM (GiB, 24 GiB card limit dashed) · Y = wall time (s, lower is better) · bottom-left = ideal sweet spot</text>',
    ]

    for tick in range(0, int(ymax) + 1, 50):
        y = py(tick)
        out.append(f'  <line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{TRACK}" stroke-width="1"/>')
        out.append(f'  <text x="{x0 - 12}" y="{y + 4:.1f}" text-anchor="end" class="m" font-size="10.5" fill="{DIM}">{tick}s</text>')

    for xv in (0, 6, 12, 18, 24):
        x = px(xv)
        col = "#7F1D1D" if xv == 24 else TRACK
        dash = ' stroke-dasharray="6 4"' if xv == 24 else ""
        out.append(f'  <line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}" stroke="{col}" stroke-width="{1.5 if xv == 24 else 1}"{dash}/>')
        lbl = "24 GiB max" if xv == 24 else f"{xv} GiB"
        out.append(f'  <text x="{x:.1f}" y="{y1 + 22}" text-anchor="middle" class="m" font-size="10.5" fill="{ACCENT_HI if xv == 24 else DIM}">{lbl}</text>')

    out.append(f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 42}" text-anchor="middle" class="m" font-size="10.5" fill="{DIM}">peak GPU memory used (GiB)</text>')

    for p in pts:
        cx, cy = px(p["vram_gib"]), py(p["wall_s"])
        tone = p.get("tone", "neutral")
        col = ACCENT if tone == "accent" else (TEAL if tone == "teal" else NEUTRAL_A)
        r = 6.5 if tone in ("accent", "teal") else 5.0
        out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{BG}" stroke="{col}" stroke-width="2.5"/>')
        if tone in ("accent", "teal"):
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.5" fill="{col}"/>')

        dx = float(p.get("dx", 10))
        dy = float(p.get("dy", -10))
        anchor = "end" if dx < 0 else "start"
        tx, ty = cx + dx, cy + dy
        if math.hypot(dx, dy) >= 22.0:
            ex = tx + 4 if dx < 0 else tx - 4
            out.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ty + 4:.1f}" stroke="{STROKE}" stroke-width="1" stroke-dasharray="2 2"/>')
        out.append(
            f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" class="m" font-size="10.4" font-weight="600" fill="{TEXT if tone != "neutral" else SUB}">{esc(p["label"])}</text>'
        )
        out.append(
            f'  <text x="{tx:.1f}" y="{ty + 13:.1f}" text-anchor="{anchor}" class="m" font-size="9.4" fill="{MUTED if tone != "neutral" else DIM}">{p["vram_gib"]:.2f} GiB · {p["wall_s"]:.1f}s</text>'
        )

    out.append("</svg>")
    (DASH / "chart-vram-pareto.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    spec = load_dashboard_spec()
    make_hero(spec)
    make_badges(spec)
    chart_minimax(spec)
    chart_wan22(spec)
    chart_imagegen(spec)
    chart_pareto(spec)
    generated = [ASSETS / "hero-banner.svg", *sorted(DASH.glob("*.svg"))]
    for f in generated:
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
