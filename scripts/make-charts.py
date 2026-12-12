#!/usr/bin/env python3
"""Deterministic SVG visual generator for rtx3090-videogen-lab.

Reads `benchmarks/results.json` (single source of truth) and generates:
  - assets/hero-banner.svg
  - assets/dashboard/badge-*.svg (6 instrumentation badges with tailored micro-visuals)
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
NAV = ASSETS / "nav"

# Obsidian + Ember-Amber / Cyan-Teal architectural palette (GitHub Dark native)
BG_DEEP = "#080A0F"
BG = "#0B0D13"
SURFACE = "#111520"
SURFACE_HI = "#161B29"
TRACK = "#181C28"
HAIRLINE = "#1E2434"
STROKE = "#262D40"
STROKE_HI = "#854014"

TEXT = "#F5F2EC"
SUB = "#CBC6BE"
MUTED = "#8E8980"
DIM = "#635F57"

ACCENT = "#F97316"
ACCENT_HI = "#FB923C"
ACCENT_SOFT = "#FDBA74"
ACCENT_DIM = "#7C3D12"

TEAL = "#14B8A6"
TEAL_HI = "#2DD4BF"
TEAL_SOFT = "#5EEAD4"
TEAL_DIM = "#115E59"

SLATE = "#7A8091"
SLATE_DIM = "#3B404F"
LIMIT_RED = "#991B1B"

STYLE = """  <style>
    .s { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'IBM Plex Sans', Helvetica, Arial, sans-serif; }
    .m { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  </style>"""


def esc(v: object) -> str:
    return html.escape(str(v))


def shared_defs(prefix: str = "") -> str:
    p = f"{prefix}-" if prefix else ""
    return f"""  <defs>
    <linearGradient id="{p}bg-canvas" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0D1018"/>
      <stop offset="100%" stop-color="#080A0F"/>
    </linearGradient>
    <linearGradient id="{p}card-surface" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#141824"/>
      <stop offset="100%" stop-color="#0B0D13"/>
    </linearGradient>
    <linearGradient id="{p}amber-card" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1B130E"/>
      <stop offset="100%" stop-color="#0E0D10"/>
    </linearGradient>
    <linearGradient id="{p}teal-card" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0D191B"/>
      <stop offset="100%" stop-color="#0B0E13"/>
    </linearGradient>
    <linearGradient id="{p}bar-amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#C2410C"/>
      <stop offset="65%" stop-color="#F97316"/>
      <stop offset="100%" stop-color="#FDBA74"/>
    </linearGradient>
    <linearGradient id="{p}bar-teal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="65%" stop-color="#14B8A6"/>
      <stop offset="100%" stop-color="#5EEAD4"/>
    </linearGradient>
    <linearGradient id="{p}bar-slate" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#3A4050"/>
      <stop offset="100%" stop-color="#767C8D"/>
    </linearGradient>
    <radialGradient id="{p}glow-amber" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#F97316" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#F97316" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="{p}glow-teal" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#14B8A6" stop-opacity="0.15"/>
      <stop offset="100%" stop-color="#14B8A6" stop-opacity="0"/>
    </radialGradient>
    <pattern id="{p}hatch-neutral" width="7" height="7" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="7" stroke="#252C3E" stroke-width="1.5"/>
    </pattern>
    <pattern id="{p}hatch-amber" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="#F97316" stroke-opacity="0.34" stroke-width="1.5"/>
    </pattern>
    <pattern id="{p}hatch-teal" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="#14B8A6" stroke-opacity="0.32" stroke-width="1.5"/>
    </pattern>
    <pattern id="{p}dot-matrix" width="14" height="14" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.9" fill="#2A3245" fill-opacity="0.65"/>
    </pattern>
  </defs>"""


def svg_head(w: int, h: int, title: str, desc: str, rx: int = 12, border: str = STROKE, prefix: str = "") -> str:
    p = f"{prefix}-" if prefix else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(desc)}">
  <title>{esc(title)}</title>
  <desc>{esc(desc)}</desc>
{STYLE}
{shared_defs(prefix)}
  <rect width="{w}" height="{h}" rx="{rx}" fill="url(#{p}bg-canvas)"/>
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="{rx - 0.5}" fill="none" stroke="{border}" stroke-width="1"/>"""


def corner_ticks(x: float, y: float, w: float, h: float, size: float = 7.0, col: str = STROKE) -> str:
    """Crisp architectural L-bracket registration marks on all four corners."""
    x2, y2 = x + w, y + h
    d = (
        f"M{x:.1f} {y + size:.1f} V{y:.1f} H{x + size:.1f} "
        f"M{x2 - size:.1f} {y:.1f} H{x2:.1f} V{y + size:.1f} "
        f"M{x:.1f} {y2 - size:.1f} V{y2:.1f} H{x + size:.1f} "
        f"M{x2 - size:.1f} {y2:.1f} H{x2:.1f} V{y2 - size:.1f}"
    )
    return f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="1.25" stroke-linecap="square"/>'


def crosshair(x: float, y: float, col: str = "#38415A") -> str:
    return f'  <path d="M{x - 3:.1f} {y:.1f} H{x + 3:.1f} M{x:.1f} {y - 3:.1f} V{y + 3:.1f}" stroke="{col}" stroke-width="1"/>'


def pill(x: float, y: float, w: float, h: float, text: str, fill: str, stroke: str, text_col: str, font_size: float = 9.5, cls: str = "m", weight: int = 600) -> str:
    cy = y + h / 2.0 + font_size * 0.35
    cx = x + w / 2.0
    return (
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2.0:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>\n'
        f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" class="{cls}" font-size="{font_size}" font-weight="{weight}" fill="{text_col}">{esc(text)}</text>'
    )


def arc_path(cx: float, cy: float, r: float, deg_start: float, deg_end: float) -> str:
    """SVG elliptical arc path clockwise from 12 o'clock (-90 deg)."""
    a0 = math.radians(deg_start - 90.0)
    a1 = math.radians(deg_end - 90.0)
    x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
    large = 1 if (deg_end - deg_start) > 180.0 else 0
    return f"M{x0:.2f} {y0:.2f} A{r:.2f} {r:.2f} 0 {large} 1 {x1:.2f} {y1:.2f}"


def load_dashboard_spec() -> dict:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if "dashboard" not in data:
        raise KeyError("benchmarks/results.json is missing top-level 'dashboard' block")
    return data["dashboard"]


def make_hero(spec: dict) -> None:
    h = spec["hero"]
    W, H = 1200, 368
    out = [
        svg_head(W, H, h["title"], h["aria"], rx=12, border=STROKE, prefix="h"),
        # Top inner specular edge
        '  <line x1="16" y1="1" x2="1184" y2="1" stroke="#FFFFFF" stroke-opacity="0.06" stroke-width="1"/>',
        f'  <rect x="36" y="0" width="220" height="2" fill="url(#h-bar-amber)"/>',
        # Architectural blueprint frame hairlines
        f'  <line x1="36" y1="14" x2="36" y2="354" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <line x1="684" y1="14" x2="684" y2="354" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <line x1="1164" y1="14" x2="1164" y2="354" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <line x1="14" y1="48" x2="1186" y2="48" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <line x1="14" y1="266" x2="1186" y2="266" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <line x1="14" y1="334" x2="1186" y2="334" stroke="{HAIRLINE}" stroke-width="1"/>',
        corner_ticks(14, 14, W - 28, H - 28, size=8, col="#36405A"),
    ]
    for ix in (36, 684, 1164):
        for iy in (48, 266, 334):
            out.append(crosshair(ix, iy))

    # Top eyebrow bar (y=12..48)
    out.extend([
        '  <rect x="52" y="19" width="22" height="11" rx="2" fill="url(#h-hatch-amber)" stroke="#7C3D12" stroke-width="0.8"/>',
        f'  <text x="84" y="28.5" class="m" font-size="10.5" font-weight="600" letter-spacing="0.8" fill="{MUTED}">SAYOMIYORI // HARDWARE BENCHMARK LAB</text>',
        pill(378, 15, 134, 20, "RTX 3090 · SM_86", "#1D130D", ACCENT_DIM, ACCENT_HI, font_size=9.2),
        f'  <circle cx="706" cy="25" r="3.5" fill="{TEAL}" fill-opacity="0.25"/>',
        f'  <circle cx="706" cy="25" r="2" fill="{TEAL_HI}"/>',
        f'  <text x="717" y="28.5" class="m" font-size="10.2" font-weight="500" fill="{SUB}">CUDA_VISIBLE_DEVICES=1 · 72 VERIFIED RUNS · DEC 2026</text>',
    ])

    # Left editorial section (x=52..664, y=60..256)
    out.extend([
        '  <circle cx="240" cy="140" r="170" fill="url(#h-glow-amber)"/>',
        f'  <text x="52" y="102" class="m" font-size="37" font-weight="700" letter-spacing="-1.1" fill="{TEXT}">{esc(h["headline"])}</text>',
        f'  <text x="52" y="132" class="s" font-size="14.5" font-weight="400" fill="{SUB}">C++/CUDA, ComfyUI, Nunchaku INT4 &amp; pinned-RAM video/image inference</text>',
        f'  <text x="52" y="152" class="s" font-size="14.5" font-weight="400" fill="{MUTED}">benchmarks for the dedicated 3rd RTX 3090 of an EPYC 503 GiB LLM rig.</text>',
    ])

    # Terminal Launch Pill (no boxy nested cards; crisp CLI ribbon)
    out.extend([
        f'  <rect x="52" y="172" width="612" height="34" rx="7" fill="#090B11" stroke="{STROKE}" stroke-width="1"/>',
        f'  <text x="68" y="193" class="m" font-size="11.5" font-weight="600" fill="{ACCENT}">$</text>',
        f'  <text x="82" y="193" class="m" font-size="11.2" font-weight="500" fill="{TEXT}">tela serve --spark on --step-cache tea</text>',
        f'  <text x="366" y="193" class="m" font-size="10.2" fill="{DIM}">832×480 · 73f + audio</text>',
        pill(538, 178, 118, 22, "40.11s · 5.83×", "#1E130D", ACCENT_DIM, ACCENT_HI, font_size=9.6),
    ])

    # Runtime stack chips rail (y=222..246)
    chips = [
        ("tela v0.5.20", "#1A120E", ACCENT_DIM, ACCENT_HI, 102),
        ("LightX2V 4-step", "#1A120E", ACCENT_DIM, ACCENT_HI, 118),
        ("Nunchaku W4A4", "#0D1A1C", TEAL_DIM, TEAL_HI, 112),
        ("edge-dit.cpp", "#0D1A1C", TEAL_DIM, TEAL_HI, 96),
        ("sd.cpp", "#121622", STROKE, SUB, 66),
        ("runtime/", "#121622", STROKE, SUB, 74),
    ]
    cx_chip = 52.0
    for label, bg_c, bd_c, tx_c, cw in chips:
        out.append(pill(cx_chip, 222, cw, 22, label, bg_c, bd_c, tx_c, font_size=9.5, weight=500))
        cx_chip += cw + 8

    # Bottom Oscilloscope Strip (x=36..684, y=266..334) — borderless inline columns separated by hairlines
    kpis = h["kpis"]
    col_w = 162.0
    for idx, cell in enumerate(kpis):
        kx = 36.0 + idx * col_w
        if idx > 0:
            out.append(f'  <line x1="{kx:.1f}" y1="276" x2="{kx:.1f}" y2="324" stroke="{HAIRLINE}" stroke-width="1"/>')
        is_teal = bool(cell.get("teal", False))
        dot_c = TEAL_HI if is_teal else (ACCENT_HI if idx in (0, 2) else SUB)
        tx = kx + 14.0
        out.extend([
            f'  <rect x="{tx:.1f}" y="279" width="6" height="6" rx="1.5" fill="{dot_c}"/>',
            f'  <text x="{tx + 12:.1f}" y="285.5" class="m" font-size="9.0" font-weight="600" letter-spacing="0.2" fill="{MUTED}">{esc(cell["label"])}</text>',
            f'  <text x="{tx:.1f}" y="309" class="m" font-size="20" font-weight="700" fill="{TEXT}">{esc(cell["value"])}<tspan font-size="10.2" font-weight="400" dx="4" fill="{MUTED}">{esc(cell["unit"])}</tspan></text>',
            f'  <text x="{tx:.1f}" y="324" class="m" font-size="8.9" fill="{DIM}">{esc(cell["note"])}</text>',
        ])

    # Right Hardware & PCIe 4.0 x16 DMA Schematic (x=685..1163, y=49..333)
    out.extend([
        '  <rect x="685" y="49" width="478" height="284" fill="url(#h-dot-matrix)"/>',
        '  <circle cx="998" cy="192" r="145" fill="url(#h-glow-amber)"/>',
        f'  <text x="702" y="69" class="m" font-size="9.6" font-weight="600" letter-spacing="0.6" fill="{MUTED}">NUMA 0 · HOST-TO-DEVICE TOPOLOGY</text>',
        pill(1054, 56, 94, 18, "PCIe 4.0 ×16", "#101520", STROKE, SUB, font_size=9.0, weight=500),
    ])

    # Host Node (x=702..814, y=82..316)
    out.extend([
        f'  <rect x="702" y="82" width="112" height="234" rx="8" fill="url(#h-card-surface)" stroke="{STROKE}" stroke-width="1"/>',
        corner_ticks(702, 82, 112, 234, size=6, col="#35405A"),
        f'  <text x="714" y="104" class="m" font-size="10.8" font-weight="700" fill="{TEXT}">AMD EPYC</text>',
        f'  <text x="714" y="119" class="m" font-size="9.2" fill="{MUTED}">7543 · 32C/64T</text>',
        f'  <line x1="712" y1="130" x2="804" y2="130" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <text x="714" y="150" class="m" font-size="8.8" font-weight="600" fill="{DIM}">HOST MEMORY</text>',
        f'  <text x="714" y="170" class="m" font-size="16" font-weight="700" fill="{TEAL_HI}">503 GiB</text>',
        f'  <text x="714" y="192" class="m" font-size="9.0" fill="{SUB}">Pinned Ring</text>',
        f'  <text x="714" y="207" class="m" font-size="9.0" fill="{MUTED}">BlobStore Cache</text>',
        f'  <text x="714" y="222" class="m" font-size="9.0" fill="{MUTED}">Zero-Copy I/O</text>',
        f'  <rect x="714" y="266" width="88" height="8" rx="4" fill="{TRACK}"/>',
        '  <rect x="714" y="266" width="64" height="8" rx="4" fill="url(#h-hatch-teal)"/>',
        '  <rect x="714" y="266" width="18" height="8" rx="4" fill="url(#h-bar-teal)"/>',
        f'  <text x="714" y="290" class="m" font-size="8.8" fill="{TEAL_HI}">31.7G pinned</text>',
        f'  <text x="714" y="303" class="m" font-size="8.5" fill="{DIM}">471G free</text>',
    ])

    # Bus trunk & traces (x=814..854)
    out.extend([
        f'  <line x1="832" y1="110" x2="832" y2="284" stroke="{STROKE}" stroke-width="1.2"/>',
        f'  <line x1="814" y1="110" x2="854" y2="110" stroke="{STROKE}" stroke-width="1.2"/>',
        f'  <line x1="814" y1="284" x2="854" y2="284" stroke="{STROKE}" stroke-width="1.2"/>',
        f'  <line x1="814" y1="191" x2="854" y2="191" stroke="{ACCENT}" stroke-width="1.6"/>',
        f'  <line x1="814" y1="198" x2="854" y2="198" stroke="{TEAL}" stroke-width="1.3" stroke-dasharray="3 2.5"/>',
        f'  <circle cx="814" cy="110" r="2.6" fill="{SLATE_DIM}"/>',
        f'  <circle cx="814" cy="194" r="3.4" fill="{ACCENT_HI}"/>',
        f'  <circle cx="814" cy="284" r="2.6" fill="{SLATE_DIM}"/>',
        f'  <path d="M848 187 L854 191 L848 195" fill="none" stroke="{ACCENT_HI}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>',
    ])

    cards = h["cards"]
    # GPU 0 (y=82, h=56)
    out.extend([
        f'  <rect x="854" y="82" width="294" height="56" rx="7" fill="url(#h-card-surface)" stroke="{STROKE}" stroke-width="1"/>',
        f'  <circle cx="870" cy="100" r="3" fill="{SLATE_DIM}"/>',
        f'  <text x="881" y="103.5" class="m" font-size="11" font-weight="600" fill="{SUB}">{esc(cards[0]["slot"])} · RTX 3090</text>',
        f'  <text x="1134" y="103.5" text-anchor="end" class="m" font-size="9.8" fill="{MUTED}">{esc(cards[0]["headline"])}</text>',
        f'  <text x="870" y="121" class="m" font-size="9.3" fill="{DIM}">{esc(cards[0]["detail"])}</text>',
        f'  <rect x="870" y="128" width="262" height="3.5" rx="1.75" fill="{TRACK}"/>',
        f'  <rect x="870" y="128" width="222" height="3.5" rx="1.75" fill="{SLATE_DIM}"/>',
    ])

    # GPU 1 ACTIVE MEDIA LAB (y=147, h=96)
    out.extend([
        f'  <rect x="854" y="147" width="294" height="96" rx="8" fill="url(#h-amber-card)" stroke="{ACCENT}" stroke-width="1.35"/>',
        corner_ticks(854, 147, 294, 96, size=7, col=ACCENT_HI),
        f'  <circle cx="870" cy="166" r="5" fill="{ACCENT}" fill-opacity="0.24"/>',
        f'  <circle cx="870" cy="166" r="2.8" fill="{ACCENT_HI}"/>',
        f'  <text x="882" y="169.5" class="m" font-size="11.5" font-weight="700" fill="{TEXT}">{esc(cards[1]["slot"])} · MEDIA LAB</text>',
        pill(1050, 156, 86, 18, "SM_86 ACTIVE", "#27170C", ACCENT_DIM, ACCENT_HI, font_size=8.6),
        f'  <text x="868" y="189" class="m" font-size="9.5" fill="{SUB}">{esc(cards[1]["detail"])}</text>',
        # Split 24 GiB VRAM bar (5.43 GiB solid teal stream vs 22.8 GiB hatched amber resident)
        f'  <rect x="868" y="200" width="268" height="10" rx="5" fill="{TRACK}" stroke="{HAIRLINE}" stroke-width="0.8"/>',
        '  <rect x="868" y="200" width="254" height="10" rx="5" fill="url(#h-hatch-amber)"/>',
        '  <rect x="868" y="200" width="61" height="10" rx="5" fill="url(#h-bar-teal)"/>',
        f'  <circle cx="873" cy="227" r="3" fill="{TEAL_HI}"/>',
        f'  <text x="881" y="230.5" class="m" font-size="9.1" fill="{TEAL_HI}">5.43G stream</text>',
        f'  <circle cx="972" cy="227" r="3" fill="{ACCENT_HI}"/>',
        f'  <text x="980" y="230.5" class="m" font-size="9.1" fill="{SUB}">22.8G resident / 24G</text>',
    ])

    # GPU 2 (y=252, h=64)
    out.extend([
        f'  <rect x="854" y="252" width="294" height="64" rx="7" fill="url(#h-card-surface)" stroke="{STROKE}" stroke-width="1"/>',
        f'  <circle cx="870" cy="271" r="3" fill="{SLATE_DIM}"/>',
        f'  <text x="881" y="274.5" class="m" font-size="11" font-weight="600" fill="{SUB}">{esc(cards[2]["slot"])} · RTX 3090</text>',
        f'  <text x="1134" y="274.5" text-anchor="end" class="m" font-size="9.8" fill="{MUTED}">{esc(cards[2]["headline"])}</text>',
        f'  <text x="870" y="292" class="m" font-size="9.3" fill="{DIM}">{esc(cards[2]["detail"])}</text>',
        f'  <rect x="870" y="302" width="262" height="3.5" rx="1.75" fill="{TRACK}"/>',
        f'  <rect x="870" y="302" width="240" height="3.5" rx="1.75" fill="{SLATE_DIM}"/>',
    ])

    # Bottom footer bar (y=334..368)
    out.extend([
        f'  <text x="52" y="354" class="m" font-size="9.8" fill="{DIM}">ffprobe · PyAV · PNG + VMAF / SSIM / LPIPS / OpenCLIP verified</text>',
        f'  <text x="1148" y="354" text-anchor="end" class="m" font-size="9.8" fill="{DIM}">upstream: sfumato-ai/tela#309 · github.com/sayomiyori</text>',
        "</svg>",
    ])
    (ASSETS / "hero-banner.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def _badge_micro_visual(filename: str, p: str) -> list[str]:
    """Distinct MotionSites-inspired hardware instrumentation micro-visuals inside x=244..340, y=42..108."""
    if filename == "badge-minimax-speedup.svg":
        # Circular radial gauge: 82.9% wall-clock cut (233.89s -> 40.11s)
        cx, cy, r = 296.0, 74.0, 27.0
        end_deg = 360.0 * 0.829
        return [
            f'  <circle cx="{cx}" cy="{cy}" r="{r - 5}" fill="url(#{p}hatch-amber)" fill-opacity="0.45"/>',
            f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{TRACK}" stroke-width="5.5"/>',
            f'  <path d="{arc_path(cx, cy, r, 0.0, end_deg)}" fill="none" stroke="url(#{p}bar-amber)" stroke-width="5.5" stroke-linecap="round"/>',
            f'  <text x="{cx}" y="{cy + 2:.1f}" text-anchor="middle" class="m" font-size="11.5" font-weight="700" fill="{ACCENT_SOFT}">-83%</text>',
            f'  <text x="{cx}" y="{cy + 13:.1f}" text-anchor="middle" class="m" font-size="7.6" fill="{MUTED}">TIME</text>',
        ]

    if filename == "badge-vram-streaming.svg":
        # 4x3 = 12-cell 24 GiB VRAM wafer map: 3 cells (5.43G / 24G) lit teal, 9 hatched free
        g = []
        cw, ch, gap = 19.0, 14.0, 4.0
        x0, y0 = 250.0, 45.0
        for row in range(3):
            for col in range(4):
                idx = row * 4 + col
                rx = x0 + col * (cw + gap)
                ry = y0 + row * (ch + gap)
                if idx < 3:
                    g.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cw}" height="{ch}" rx="3" fill="url(#{p}bar-teal)"/>')
                else:
                    g.append(
                        f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cw}" height="{ch}" rx="3" fill="url(#{p}hatch-teal)" stroke="{TEAL_DIM}" stroke-width="0.7"/>'
                    )
        g.append(f'  <text x="294" y="106" text-anchor="middle" class="m" font-size="8.2" font-weight="600" fill="{TEAL_HI}">18.6 GiB FREE</text>')
        return g

    if filename == "badge-wan22-speed.svg":
        # Step compression capsule: 20-step (347.5s) -> 4-step (44.7s)
        return [
            f'  <text x="248" y="51" class="m" font-size="8.2" fill="{MUTED}">20-STEP BASE</text>',
            f'  <text x="340" y="51" text-anchor="end" class="m" font-size="8.2" fill="{DIM}">347.5s</text>',
            f'  <rect x="248" y="56" width="92" height="10" rx="5" fill="url(#{p}hatch-amber)" stroke="{ACCENT_DIM}" stroke-width="0.8"/>',
            f'  <text x="248" y="83" class="m" font-size="8.2" font-weight="600" fill="{ACCENT_HI}">4-STEP LORA</text>',
            f'  <text x="340" y="83" text-anchor="end" class="m" font-size="8.2" font-weight="600" fill="{TEXT}">44.7s</text>',
            f'  <rect x="248" y="88" width="92" height="10" rx="5" fill="{TRACK}"/>',
            f'  <rect x="248" y="88" width="14" height="10" rx="5" fill="url(#{p}bar-amber)"/>',
            f'  <circle cx="262" cy="93" r="3" fill="{ACCENT_SOFT}"/>',
        ]

    if filename == "badge-imagegen-warm.svg":
        # 5-bar speed equalizer: 2.51s (fastest), 2.64s, 3.02s, 3.29s, 5.52s (taller = faster)
        bars = [
            (46, f"url(#{p}bar-amber)", ACCENT_SOFT, True),
            (41, f"url(#{p}bar-teal)", TEAL_HI, False),
            (32, SLATE, SLATE, False),
            (28, f"url(#{p}bar-teal)", TEAL_HI, False),
            (15, SLATE_DIM, DIM, False),
        ]
        g = [f'  <line x1="250" y1="96" x2="338" y2="96" stroke="{HAIRLINE}" stroke-width="1"/>']
        bx = 254.0
        for bh, fill_c, dot_c, lead in bars:
            by = 95.0 - bh
            g.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="11" height="{bh}" rx="3" fill="{fill_c}"/>')
            if lead:
                g.append(f'  <circle cx="{bx + 5.5:.1f}" cy="{by - 6:.1f}" r="2.5" fill="{dot_c}"/>')
            bx += 17.0
        g.append(f'  <text x="294" y="107" text-anchor="middle" class="m" font-size="8.0" font-weight="600" fill="{ACCENT_HI}">2.51s FASTEST</text>')
        return g

    if filename == "badge-warm-encode.svg":
        # 3-stage latency decay curve: 21.1s -> 0.62s -> 0.00s BlobStore hit
        return [
            f'  <polygon points="252,52 294,88 334,92 334,95 252,95" fill="url(#{p}hatch-teal)" fill-opacity="0.55"/>',
            f'  <polyline points="252,52 294,88 334,92" fill="none" stroke="{TEAL_HI}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
            f'  <circle cx="252" cy="52" r="3" fill="{BG}" stroke="{MUTED}" stroke-width="1.5"/>',
            f'  <circle cx="294" cy="88" r="3" fill="{BG}" stroke="{TEAL}" stroke-width="1.5"/>',
            f'  <circle cx="334" cy="92" r="6" fill="{TEAL}" fill-opacity="0.25"/>',
            f'  <circle cx="334" cy="92" r="3" fill="{TEAL_SOFT}"/>',
            f'  <text x="252" y="45" class="m" font-size="7.8" fill="{DIM}">21.1s</text>',
            f'  <text x="294" y="80" text-anchor="middle" class="m" font-size="7.8" fill="{MUTED}">0.62s</text>',
            f'  <text x="336" y="106" text-anchor="end" class="m" font-size="8.2" font-weight="600" fill="{TEAL_HI}">0.00s HIT</text>',
        ]

    # badge-engines-tested.svg: 7 benchmarked runtime bars + SSIM 1.00 verified
    widths = [74, 68, 60, 52, 44, 38, 30]
    fills = [f"url(#{p}bar-amber)", f"url(#{p}bar-amber)", f"url(#{p}bar-teal)", f"url(#{p}bar-teal)", SLATE, SLATE, SLATE_DIM]
    g = []
    ry = 45.0
    for rw, fc in zip(widths, fills):
        g.append(f'  <rect x="254" y="{ry:.1f}" width="84" height="4.5" rx="2.25" fill="{TRACK}"/>')
        g.append(f'  <rect x="254" y="{ry:.1f}" width="{rw}" height="4.5" rx="2.25" fill="{fc}"/>')
        ry += 7.5
    g.append(f'  <text x="296" y="107" text-anchor="middle" class="m" font-size="8.1" font-weight="600" fill="{SUB}">SSIM 1.00 AUDITED</text>')
    return g


def make_badges(spec: dict) -> None:
    DASH.mkdir(parents=True, exist_ok=True)
    badge_meta = {
        "badge-minimax-speedup.svg": ("VIDEO+AUDIO", "01 // −83% WALL"),
        "badge-vram-streaming.svg": ("PCIe STREAM", "02 // −77% VRAM"),
        "badge-wan22-speed.svg": ("28B MOE LORA", "03 // 20→4 STEPS"),
        "badge-imagegen-warm.svg": ("1024PX IMAGE", "04 // SAGE + GGUF"),
        "badge-warm-encode.svg": ("32B ENCODER", "05 // BLOBSTORE"),
        "badge-engines-tested.svg": ("COVERAGE", "06 // 7 ENGINES"),
    }
    for idx, b in enumerate(spec["badges"]):
        W, H = 360, 166
        p = f"b{idx}"
        tone = b.get("tone", "neutral")
        if tone == "accent":
            border, gleam, chip_bg, chip_bd, chip_tx = STROKE_HI, f"url(#{p}-bar-amber)", "#21150D", ACCENT_DIM, ACCENT_HI
        elif tone == "teal":
            border, gleam, chip_bg, chip_bd, chip_tx = TEAL_DIM, f"url(#{p}-bar-teal)", "#0D1A1C", TEAL_DIM, TEAL_HI
        else:
            border, gleam, chip_bg, chip_bd, chip_tx = STROKE, f"url(#{p}-bar-slate)", "#141824", STROKE, SUB

        cat, tag = badge_meta[b["filename"]]
        line2 = str(b["line2"]).replace(" -> ", " → ")
        cw = max(72, len(cat) * 6.5 + 18)

        out = [
            f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(b['aria'])}">
  <title>{esc(b['title'])}</title>
  <desc>{esc(b['line1'])} · {esc(line2)}</desc>
{STYLE}
{shared_defs(p)}
  <rect width="{W}" height="{H}" rx="11" fill="url(#{p}-card-surface)"/>
  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10.5" fill="none" stroke="{border}" stroke-width="1"/>
  <rect x="20" y="0.5" width="96" height="2" rx="1" fill="{gleam}"/>""",
            corner_ticks(8, 8, W - 16, H - 16, size=5.5, col="#2C3448"),
            pill(20, 14, cw, 18, cat, chip_bg, chip_bd, chip_tx, font_size=8.4),
            f'  <text x="340" y="26.5" text-anchor="end" class="m" font-size="9.0" font-weight="500" fill="{DIM}">{esc(tag)}</text>',
            f'  <text x="20" y="74" class="m" font-size="34" font-weight="700" letter-spacing="-1.0" fill="{TEXT}">{esc(b["value"])}<tspan font-size="12.5" font-weight="400" letter-spacing="0" dx="5" fill="{MUTED}">{esc(b["unit"])}</tspan></text>',
            f'  <text x="20" y="100" class="s" font-size="13.2" font-weight="600" fill="{TEXT}">{esc(b["title"])}</text>',
            *_badge_micro_visual(b["filename"], p),
            f'  <line x1="20" y1="115" x2="340" y2="115" stroke="{HAIRLINE}" stroke-width="1"/>',
            f'  <text x="20" y="133" class="m" font-size="9.9" fill="{SUB}">{esc(b["line1"])}</text>',
            f'  <text x="20" y="150" class="m" font-size="9.3" fill="{DIM}">{esc(line2)}</text>',
            "</svg>",
        ]
        (DASH / b["filename"]).write_text("\n".join(out) + "\n", encoding="utf-8")


def _render_track_rows(
    out: list[str],
    rows: list[dict],
    prefix: str,
    y_start: float,
    row_h: float,
    x0: float,
    x1: float,
    vmax: float,
    tick_step: int,
    pill_fn,
    w: int = 1080,
) -> float:
    """Render shared horizontal telemetry bars with axis gridlines and return bottom y."""
    px = lambda v: x0 + (x1 - x0) * (v / vmax)
    y_end = y_start + row_h * len(rows)

    for tick in range(0, int(vmax) + 1, tick_step):
        x = px(tick)
        out.append(f'  <line x1="{x:.1f}" y1="{y_start - 4}" x2="{x:.1f}" y2="{y_end}" stroke="{HAIRLINE}" stroke-width="1" stroke-dasharray="2 3"/>')
        out.append(f'  <text x="{x:.1f}" y="{y_end + 19}" text-anchor="middle" class="m" font-size="10" fill="{DIM}">{tick}s</text>')
    out.append(f'  <line x1="{x0:.0f}" y1="{y_end}" x2="{x1:.0f}" y2="{y_end}" stroke="{STROKE}" stroke-width="1"/>')

    for i, r in enumerate(rows):
        y = y_start + i * row_h
        tone = r.get("tone", "neutral")
        is_hi = tone in ("accent", "teal")

        if i > 0:
            out.append(f'  <line x1="28" y1="{y}" x2="{w - 28}" y2="{y}" stroke="{HAIRLINE}" stroke-width="0.9"/>')
        if tone == "accent":
            out.append(f'  <rect x="24" y="{y + 3}" width="{w - 48}" height="{row_h - 6}" rx="7" fill="#17110E" fill-opacity="0.72"/>')
        elif tone == "teal":
            out.append(f'  <rect x="24" y="{y + 3}" width="{w - 48}" height="{row_h - 6}" rx="7" fill="#0C1719" fill-opacity="0.72"/>')

        rank_fill = "#24160D" if tone == "accent" else ("#0D1B1D" if tone == "teal" else "#141824")
        rank_stroke = ACCENT_DIM if tone == "accent" else (TEAL_DIM if tone == "teal" else STROKE)
        rank_txt = ACCENT_HI if tone == "accent" else (TEAL_HI if tone == "teal" else MUTED)
        out.append(pill(32, y + (row_h - 20) / 2, 24, 20, f"{i + 1:02d}", rank_fill, rank_stroke, rank_txt, font_size=9.0))

        out.append(f'  <text x="66" y="{y + 22}" class="s" font-size="12.4" font-weight="{600 if is_hi else 500}" fill="{TEXT}">{esc(r["label"])}</text>')
        out.append(f'  <text x="66" y="{y + 38.5}" class="m" font-size="9.4" fill="{MUTED if is_hi else DIM}">{esc(r["detail"])}</text>')

        rail_y = y + (row_h - 10) / 2
        bw = max(px(r["wall_s"]) - x0, 6.0)
        bar_grad = f"url(#{prefix}-bar-amber)" if tone == "accent" else (f"url(#{prefix}-bar-teal)" if tone == "teal" else f"url(#{prefix}-bar-slate)")
        node_c = ACCENT_SOFT if tone == "accent" else (TEAL_SOFT if tone == "teal" else SLATE)
        halo_c = ACCENT if tone == "accent" else (TEAL if tone == "teal" else SLATE)

        out.append(f'  <rect x="{x0:.0f}" y="{rail_y + 2}" width="{x1 - x0:.0f}" height="6" rx="3" fill="{TRACK}"/>')
        if is_hi:
            out.append(f'  <rect x="{x0:.0f}" y="{rail_y + 2}" width="{x1 - x0:.0f}" height="6" rx="3" fill="url(#{prefix}-hatch-neutral)" fill-opacity="0.7"/>')
        out.append(f'  <rect x="{x0:.0f}" y="{rail_y}" width="{bw:.1f}" height="10" rx="5" fill="{bar_grad}"/>')
        nx = min(x0 + bw, x1)
        if is_hi:
            out.append(f'  <circle cx="{nx:.1f}" cy="{rail_y + 5}" r="6.5" fill="{halo_c}" fill-opacity="0.22"/>')
        out.append(f'  <circle cx="{nx:.1f}" cy="{rail_y + 5}" r="3.8" fill="{BG}" stroke="{node_c}" stroke-width="2"/>')

        out.append(
            f'  <text x="892" y="{y + 31}" text-anchor="end" class="m" font-size="12.4" font-weight="{700 if is_hi else 500}" fill="{TEXT if is_hi else SUB}">{r["wall_s"]:.2f} s</text>'
        )
        p_txt, p_bg, p_bd, p_tx = pill_fn(r)
        out.append(pill(906, y + (row_h - 23) / 2, 148, 23, p_txt, p_bg, p_bd, p_tx, font_size=9.2))

    return y_end


def render_track_chart(
    filename: str,
    prefix: str,
    eyebrow: str,
    title: str,
    subtitle: str,
    aria: str,
    rows: list[dict],
    tick_step: int,
    max_pad: float,
    round_to: float,
    pill_fn,
    legend_labels: tuple[str, str, str],
    header_col4: str = "EFFICIENCY",
) -> None:
    """Shared architectural capsule-track renderer for benchmark comparison charts."""
    W, ROW_H, PAD_T, BOT = 1080, 56, 128, 52
    H = PAD_T + ROW_H * len(rows) + BOT
    x0, x1 = 354.0, 810.0
    vmax = float(math.ceil((max(r["wall_s"] for r in rows) + max_pad) / round_to) * round_to)

    out = [
        svg_head(W, H, title, aria, rx=12, border=STROKE, prefix=prefix),
        f'  <line x1="16" y1="1" x2="{W - 16}" y2="1" stroke="#FFFFFF" stroke-opacity="0.06" stroke-width="1"/>',
        f'  <rect x="34" y="0" width="176" height="2" fill="url(#{prefix}-bar-amber)"/>',
        corner_ticks(12, 12, W - 24, H - 24, size=7, col="#2C3448"),
        f'  <rect x="34" y="21" width="18" height="10" rx="2" fill="url(#{prefix}-hatch-amber)" stroke="{ACCENT_DIM}" stroke-width="0.8"/>',
        f'  <text x="60" y="29.5" class="m" font-size="10.0" font-weight="600" letter-spacing="0.7" fill="{MUTED}">{esc(eyebrow)}</text>',
        pill(700, 18, 114, 20, legend_labels[0], "#1D130D", ACCENT_DIM, ACCENT_HI, font_size=8.7, weight=500),
        pill(822, 18, 126, 20, legend_labels[1], "#0D1A1C", TEAL_DIM, TEAL_HI, font_size=8.7, weight=500),
        pill(956, 18, 96, 20, legend_labels[2], "#141824", STROKE, SUB, font_size=8.7, weight=500),
        f'  <text x="34" y="59" class="s" font-size="19.5" font-weight="700" letter-spacing="-0.3" fill="{TEXT}">{esc(title)}</text>',
        f'  <text x="34" y="80" class="m" font-size="10.8" fill="{MUTED}">{esc(subtitle)}</text>',
        f'  <line x1="24" y1="94" x2="{W - 24}" y2="94" stroke="{HAIRLINE}" stroke-width="1"/>',
        f'  <text x="34" y="114" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">#</text>',
        f'  <text x="64" y="114" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">ENGINE &amp; CONFIGURATION</text>',
        f'  <text x="{x0:.0f}" y="114" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">WALL-CLOCK TELEMETRY (LOWER IS BETTER)</text>',
        f'  <text x="892" y="114" text-anchor="end" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">LATENCY</text>',
        f'  <text x="980" y="114" text-anchor="middle" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">{esc(header_col4)}</text>',
    ]
    _render_track_rows(out, rows, prefix, PAD_T, ROW_H, x0, x1, vmax, tick_step, pill_fn, w=W)
    out.append("</svg>")
    (DASH / filename).write_text("\n".join(out) + "\n", encoding="utf-8")


def _pill_style(tone: str) -> tuple[str, str, str]:
    if tone == "accent":
        return "#21150D", ACCENT_DIM, ACCENT_HI
    if tone == "teal":
        return "#0D1C1E", TEAL_DIM, TEAL_HI
    return "#141824", STROKE, SUB


def chart_minimax(spec: dict) -> None:
    render_track_chart(
        filename="chart-minimax-h3.svg",
        prefix="c1",
        eyebrow="BENCHMARK 01 // MINIMAX-H3 FL2VA (832×480, 73F + STEREO AUDIO)",
        title="MiniMax-H3 FL2VA: 5.83× Speedup & 5.43 GiB Zero-Penalty Streaming",
        subtitle="GPU 1 isolated · 25 steps · euler · cfg=1.0 · INT8-ConvRot · persistent prompt BlobStore eliminates 32B encode",
        aria="End-to-end wall clock seconds for MiniMax-H3 video+audio across ComfyUI and tela configurations",
        rows=spec["minimax_h3"],
        tick_step=50,
        max_pad=16.0,
        round_to=50.0,
        pill_fn=lambda r: (f"{r['speedup']} · {r['vram_gib']:.2f}G", *_pill_style(r.get("tone", "neutral"))),
        legend_labels=("Speed Leader", "5.43 GiB Stream", "Baseline"),
        header_col4="SPEEDUP · VRAM",
    )


def chart_wan22(spec: dict) -> None:
    render_track_chart(
        filename="chart-wan22-acceleration.svg",
        prefix="c2",
        eyebrow="BENCHMARK 02 // WAN 2.2 TI2V 5B & T2V A14B MOE (832×480, 49 FRAMES)",
        title="Wan 2.2 Acceleration: LightX2V 4-Step LoRA (7.78×) & EasyCache Low-VRAM",
        subtitle="28B dual-expert MoE + 5B dense across ComfyUI + SageAttention 1.0.6, LightX2V LoRA, and stable-diffusion.cpp",
        aria="Wan 2.2 TI2V 5B and Wan 2.2 T2V A14B FP8 timings across ComfyUI, LightX2V 4-step LoRA, and sd.cpp",
        rows=spec["wan22"],
        tick_step=50,
        max_pad=22.0,
        round_to=50.0,
        pill_fn=lambda r: (str(r["note"]), *_pill_style(r.get("tone", "neutral"))),
        legend_labels=("Fastest / Class", "Lowest VRAM", "Baseline"),
        header_col4="VRAM · SPEEDUP",
    )


def chart_imagegen(spec: dict) -> None:
    render_track_chart(
        filename="chart-imagegen-3090.svg",
        prefix="c3",
        eyebrow="BENCHMARK 03 // 1024×1024 IMAGE GENERATION (FLUX.2-KLEIN-4B & Z-IMAGE-TURBO)",
        title="1024×1024 Image Gen: Warm Daemons, Nunchaku SVDQ INT4 & edge-dit.cpp",
        subtitle="PyTorch + SageAttention vs Nunchaku W4A4 vs pure-C++ edge-dit.cpp & stable-diffusion.cpp on RTX 3090",
        aria="Cold CLI vs warm server latency across ComfyUI, SageAttention, Nunchaku INT4, edge-dit.cpp, and sd.cpp",
        rows=spec["imagegen"],
        tick_step=5,
        max_pad=2.0,
        round_to=5.0,
        pill_fn=lambda r: (f"{r['vram_gib']:.2f} GiB peak", *_pill_style(r.get("tone", "neutral"))),
        legend_labels=("Fastest Warm", "GGUF / W4A4", "Cold / Native"),
        header_col4="PEAK VRAM",
    )


def chart_pareto(spec: dict) -> None:
    pts = spec["pareto"]
    W, H = 1080, 530
    x0, x1, y0, y1 = 96.0, 1026.0, 120.0, 456.0
    xmax, ymax = 26.0, 400.0
    px = lambda v: x0 + (x1 - x0) * (v / xmax)
    py = lambda v: y1 - (y1 - y0) * (v / ymax)

    out = [
        svg_head(
            W,
            H,
            "VRAM vs Latency Pareto Frontier on RTX 3090 (24 GiB)",
            "Peak VRAM GiB against generation time seconds showing 5.43 GiB zero-penalty host RAM streaming vs full-VRAM runs",
            rx=12,
            border=STROKE,
            prefix="c4",
        ),
        f'  <line x1="16" y1="1" x2="{W - 16}" y2="1" stroke="#FFFFFF" stroke-opacity="0.06" stroke-width="1"/>',
        f'  <rect x="34" y="0" width="176" height="2" fill="url(#c4-bar-teal)"/>',
        corner_ticks(12, 12, W - 24, H - 24, size=7, col="#2C3448"),
        '  <rect x="34" y="21" width="18" height="10" rx="2" fill="url(#c4-hatch-teal)" stroke="#115E59" stroke-width="0.8"/>',
        f'  <text x="60" y="29.5" class="m" font-size="10.0" font-weight="600" letter-spacing="0.7" fill="{MUTED}">BENCHMARK 04 // MEMORY VS LATENCY PARETO SPACE</text>',
        pill(716, 18, 126, 20, "Host-RAM Stream", "#0D1A1C", TEAL_DIM, TEAL_HI, font_size=8.7, weight=500),
        pill(850, 18, 114, 20, "Fast 24G Runs", "#1D130D", ACCENT_DIM, ACCENT_HI, font_size=8.7, weight=500),
        pill(972, 18, 82, 20, "Baselines", "#141824", STROKE, SUB, font_size=8.7, weight=500),
        f'  <text x="34" y="59" class="s" font-size="19.5" font-weight="700" letter-spacing="-0.3" fill="{TEXT}">VRAM vs Latency Frontier: 503 GiB Host RAM Around a 24 GiB Card</text>',
        f'  <text x="34" y="80" class="m" font-size="10.8" fill="{MUTED}">X = peak GPU VRAM (GiB, 24 GiB limit wall) · Y = wall time (s, lower is better) · bottom-left = Pareto optimal</text>',
        f'  <line x1="24" y1="94" x2="{W - 24}" y2="94" stroke="{HAIRLINE}" stroke-width="1"/>',
    ]

    # Sweet-spot diagonal-hatched region (<=16 GiB, <=105s) + 24 GiB limit overflow region
    sw_x, sw_y = px(16.0), py(105.0)
    lim_x = px(24.0)
    out.extend([
        f'  <rect x="{x0:.1f}" y="{sw_y:.1f}" width="{sw_x - x0:.1f}" height="{y1 - sw_y:.1f}" rx="6" fill="url(#c4-hatch-teal)" fill-opacity="0.32" stroke="{TEAL_DIM}" stroke-width="1" stroke-dasharray="4 4"/>',
        f'  <text x="{x0 + 4:.1f}" y="{sw_y - 8:.1f}" class="m" font-size="9.0" font-weight="600" fill="{TEAL_HI}">STREAMING &amp; GGUF SWEET SPOT (≤ 16 GiB · ≤ 105s)</text>',
        f'  <rect x="{lim_x:.1f}" y="{y0:.1f}" width="{x1 - lim_x:.1f}" height="{y1 - y0:.1f}" fill="url(#c4-hatch-amber)" fill-opacity="0.28"/>',
    ])

    for tick in range(0, int(ymax) + 1, 50):
        y = py(tick)
        out.append(f'  <line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke="{HAIRLINE}" stroke-width="1" stroke-dasharray="2 3"/>')
        out.append(f'  <text x="{x0 - 12:.1f}" y="{y + 3.5:.1f}" text-anchor="end" class="m" font-size="10" fill="{DIM}">{tick}s</text>')

    for xv in (0, 6, 12, 18, 24):
        x = px(xv)
        is_lim = xv == 24
        col = LIMIT_RED if is_lim else HAIRLINE
        dash = ' stroke-dasharray="6 4"' if is_lim else ' stroke-dasharray="2 3"'
        out.append(f'  <line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="{1.6 if is_lim else 1}"{dash}/>')
        lbl = "24 GiB limit" if is_lim else f"{xv} GiB"
        out.append(f'  <text x="{x:.1f}" y="{y1 + 22:.1f}" text-anchor="middle" class="m" font-size="10" fill="{ACCENT_HI if is_lim else DIM}">{lbl}</text>')

    out.extend([
        f'  <line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{STROKE}" stroke-width="1.2"/>',
        f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="{STROKE}" stroke-width="1.2"/>',
        f'  <text x="{lim_x + 14:.1f}" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="m" font-size="9.2" font-weight="600" fill="{ACCENT_HI}" transform="rotate(-90 {lim_x + 14:.1f} {(y0 + y1) / 2:.1f})">24 GiB RTX 3090 VRAM CEILING</text>',
        f'  <text x="{(x0 + x1) / 2:.1f}" y="{y1 + 46:.1f}" text-anchor="middle" class="m" font-size="10.2" fill="{DIM}">peak GPU memory used (GiB)</text>',
    ])

    # Pareto frontier dashed curve: (5.43, 51.24) -> (21.85, 33.58)
    p_a = (px(5.43), py(51.24))
    p_b = (px(21.85), py(33.58))
    out.append(
        f'  <path d="M{p_a[0]:.1f} {p_a[1]:.1f} Q {(p_a[0] + p_b[0]) / 2:.1f} {p_a[1] + 8:.1f} {p_b[0]:.1f} {p_b[1]:.1f}" '
        f'fill="none" stroke="{TEAL}" stroke-opacity="0.55" stroke-width="1.4" stroke-dasharray="5 4"/>'
    )

    # Render points and pill callouts cleanly
    for p in pts:
        cx, cy = px(p["vram_gib"]), py(p["wall_s"])
        tone = p.get("tone", "neutral")
        col = ACCENT if tone == "accent" else (TEAL if tone == "teal" else SLATE)
        node_hi = ACCENT_SOFT if tone == "accent" else (TEAL_SOFT if tone == "teal" else SUB)
        if tone in ("accent", "teal"):
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{col}" fill-opacity="0.16"/>')
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="{BG}" stroke="{col}" stroke-width="2.2"/>')
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="{node_hi}"/>')
        else:
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{BG}" stroke="{col}" stroke-width="2"/>')

        dx = float(p.get("dx", -18))
        dy = float(p.get("dy", -12))
        anchor = "end" if dx < 0 else "start"
        tx, ty = cx + dx, cy + dy

        # Crisp leader line with subtle pill box so dense labels remain airy and legible
        lbl_txt = str(p["label"])
        sub_txt = f"{p['vram_gib']:.2f} GiB · {p['wall_s']:.1f}s"
        bw = max(len(lbl_txt) * 5.8, len(sub_txt) * 5.4) + 18.0
        bh = 29.0
        bx = tx - bw if anchor == "end" else tx
        by = ty - 12.0

        ex = bx + bw if anchor == "end" else bx
        ey = by + bh / 2.0
        out.append(f'  <polyline points="{cx:.1f},{cy:.1f} {(cx + ex) / 2:.1f},{ey:.1f} {ex:.1f},{ey:.1f}" fill="none" stroke="{col}" stroke-opacity="0.45" stroke-width="1"/>')

        bd_col = ACCENT_DIM if tone == "accent" else (TEAL_DIM if tone == "teal" else STROKE)
        out.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="#0B0E16" fill-opacity="0.92" stroke="{bd_col}" stroke-width="0.9"/>')
        tx_inner = bx + bw - 9.0 if anchor == "end" else bx + 9.0
        out.append(f'  <text x="{tx_inner:.1f}" y="{by + 12:.1f}" text-anchor="{anchor}" class="m" font-size="9.5" font-weight="600" fill="{TEXT if tone != "neutral" else SUB}">{esc(lbl_txt)}</text>')
        out.append(f'  <text x="{tx_inner:.1f}" y="{by + 23.5:.1f}" text-anchor="{anchor}" class="m" font-size="8.6" fill="{node_hi if tone != "neutral" else DIM}">{esc(sub_txt)}</text>')

    out.append("</svg>")
    (DASH / "chart-vram-pareto.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def chart_upscalers(spec: dict) -> None:
    v_rows = spec.get("upscalers_video", [])
    i_rows = spec.get("upscalers_image", [])
    if not v_rows or not i_rows:
        return
    W, ROW_H = 1080, 52
    x0, x1 = 374.0, 810.0
    v_start = 150.0
    v_end = v_start + ROW_H * len(v_rows)
    i_hdr = v_end + 48.0
    i_start = i_hdr + 22.0
    H = int(i_start + ROW_H * len(i_rows) + 46)
    v_vmax = 160.0
    i_vmax = 60.0
    p_fn = lambda r: (str(r["note"]), *_pill_style(r.get("tone", "neutral")))

    out = [
        svg_head(
            W,
            H,
            "Video & 2D Image Upscaler Benchmarks on RTX 3090",
            "RelayVSR, SeedVR2 3B INT8, PULSE 2x, RealPLKSR, Kandinsky ImageSR 2.0 W4A8, DAT-2 BF16, Z-Image-Turbo and Artegra v6 edge3f",
            rx=12,
            border=STROKE,
            prefix="c5",
        ),
        f'  <line x1="16" y1="1" x2="{W - 16}" y2="1" stroke="#FFFFFF" stroke-opacity="0.06" stroke-width="1"/>',
        f'  <rect x="34" y="0" width="176" height="2" fill="url(#c5-bar-teal)"/>',
        corner_ticks(12, 12, W - 24, H - 24, size=7, col="#2C3448"),
        '  <rect x="34" y="21" width="18" height="10" rx="2" fill="url(#c5-hatch-teal)" stroke="#115E59" stroke-width="0.8"/>',
        f'  <text x="60" y="29.5" class="m" font-size="10.0" font-weight="600" letter-spacing="0.7" fill="{MUTED}">BENCHMARK 05 // VIDEO &amp; 2D IMAGE UPSCALERS (GPU 1 · 2×)</text>',
        pill(700, 18, 114, 20, "Speed / BF16 Fix", "#1D130D", ACCENT_DIM, ACCENT_HI, font_size=8.7, weight=500),
        pill(822, 18, 126, 20, "Pareto / Quality", "#0D1A1C", TEAL_DIM, TEAL_HI, font_size=8.7, weight=500),
        pill(956, 18, 96, 20, "Reference", "#141824", STROKE, SUB, font_size=8.7, weight=500),
        f'  <text x="34" y="59" class="s" font-size="19.5" font-weight="700" letter-spacing="-0.3" fill="{TEXT}">Upscalers on RTX 3090: RelayVSR (4.38s), Kandinsky W4A8 (9.1s) &amp; DAT-2 BF16</text>',
        f'  <text x="34" y="80" class="m" font-size="10.8" fill="{MUTED}">Track A: 832×480→1664×960 73f+audio · Track B: 1024→2048px PNG · VMAF/LPIPS/CLIP/halo audited on GPU 1</text>',
        f'  <line x1="24" y1="94" x2="{W - 24}" y2="94" stroke="{HAIRLINE}" stroke-width="1"/>',
        pill(34, 108, 250, 20, "TRACK A · VIDEO 2× (73F, 1664×960)", "#0D1A1C", TEAL_DIM, TEAL_HI, font_size=8.8, weight=600),
        f'  <text x="{x0:.0f}" y="121" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">WALL-CLOCK SECONDS (0–160S SCALE)</text>',
        f'  <text x="892" y="121" text-anchor="end" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">LATENCY</text>',
        f'  <text x="980" y="121" text-anchor="middle" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">VRAM · ROLE</text>',
    ]
    _render_track_rows(out, v_rows, "c5", v_start, ROW_H, x0, x1, v_vmax, 40, p_fn, w=W)

    out.extend([
        f'  <line x1="24" y1="{v_end + 28:.0f}" x2="{W - 24}" y2="{v_end + 28:.0f}" stroke="{HAIRLINE}" stroke-width="1"/>',
        pill(34, i_hdr - 12, 260, 20, "TRACK B · 2D IMAGE 2× (1024→2048 PNG)", "#1D130D", ACCENT_DIM, ACCENT_HI, font_size=8.8, weight=600),
        f'  <text x="{x0:.0f}" y="{i_hdr + 2:.0f}" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">COMPUTE / CLI SECONDS (0–60S SCALE)</text>',
        f'  <text x="892" y="{i_hdr + 2:.0f}" text-anchor="end" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">TIME</text>',
        f'  <text x="980" y="{i_hdr + 2:.0f}" text-anchor="middle" class="m" font-size="8.8" font-weight="600" letter-spacing="0.5" fill="{DIM}">VRAM · PROFILE</text>',
    ])
    _render_track_rows(out, i_rows, "c5", i_start, ROW_H, x0, x1, i_vmax, 15, p_fn, w=W)

    out.append("</svg>")
    (DASH / "chart-upscalers-3090.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def make_nav_pills() -> None:
    """Two-tone flat-square SVG hyperlink pills styled after 3x3090-ai-lab in obsidian/amber/teal."""
    NAV.mkdir(parents=True, exist_ok=True)
    tones = {
        "amber": ("#0B0E16", "#C2410C", "#F97316", "#FFF7ED"),
        "teal": ("#0B0E16", "#0F766E", "#14B8A6", "#F0FDFA"),
        "slate": ("#0B0E16", "#1B2130", "#30384E", "#E6E1D8"),
        "dim": ("#0B0E16", "#131722", "#262D40", "#CBC6BE"),
    }

    def text_w(s: str) -> float:
        return sum(7.2 if ord(ch) > 127 else 6.45 for ch in s)

    specs = [
        # Language & top doc pills (EN)
        ("lang-en-on", "LANG", "English", "amber"),
        ("lang-ru-link", "LANG", "Русский", "dim"),
        ("doc-matrix-en", "DOCS", "Borrow Matrix", "teal"),
        ("doc-stages-en", "LOG", "13 Stages", "slate"),
        ("doc-engines-en", "STACK", "Engines", "amber"),
        ("doc-upscalers-en", "VSR/ISR", "Upscalers", "teal"),
        ("doc-setup-en", "CLI", "Setup", "slate"),
        ("doc-faq-en", "HELP", "FAQ", "dim"),
        ("doc-llms", "AGENT", "llms.txt", "dim"),
        ("lab-qwen", "SISTER", "qwen4-35b-a3b-lab", "amber"),
        # Language & top doc pills (RU)
        ("lang-en-link", "LANG", "English", "dim"),
        ("lang-ru-on", "ЯЗЫК", "Русский", "amber"),
        ("doc-matrix-ru", "МАТРИЦА", "Заимствования", "teal"),
        ("doc-stages-ru", "ЛОГ", "13 этапов", "slate"),
        ("doc-engines-ru", "СТЕК", "Движки", "amber"),
        ("doc-upscalers-ru", "АПСКЕЙЛ", "Апскейлеры", "teal"),
        ("doc-setup-ru", "CLI", "Запуск", "slate"),
        ("doc-faq-ru", "СПРАВКА", "FAQ", "dim"),
        # Section quick-jump pills (EN)
        ("sec-tldr-en", "#", "TL;DR", "amber"),
        ("sec-bench-en", "#", "Benchmarks", "slate"),
        ("sec-upscalers-en", "#", "Upscalers", "teal"),
        ("sec-stack-en", "#", "3rd GPU Stack", "slate"),
        ("sec-borrow-en", "#", "What to Borrow", "dim"),
        ("sec-rig-en", "#", "Rig Topology", "dim"),
        ("sec-caveats-en", "#", "Caveats", "dim"),
        ("sec-repro-en", "#", "Reproduce", "dim"),
        ("sec-docs-en", "#", "Docs", "dim"),
        # Section quick-jump pills (RU)
        ("sec-tldr-ru", "#", "Кратко", "amber"),
        ("sec-bench-ru", "#", "Замеры", "slate"),
        ("sec-upscalers-ru", "#", "Апскейлеры", "teal"),
        ("sec-stack-ru", "#", "Стек 3-й карты", "slate"),
        ("sec-borrow-ru", "#", "Что заимствуем", "dim"),
        ("sec-rig-ru", "#", "Стенд", "dim"),
        ("sec-caveats-ru", "#", "Оговорки", "dim"),
        ("sec-repro-ru", "#", "Документы", "dim"),
    ]
    H = 22
    for name, left, right, tone in specs:
        l_bg, r_bg, bd, r_tx = tones[tone]
        lw = round(text_w(left) + 14.0)
        rw = round(text_w(right) + 16.0)
        W = lw + rw
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(left)}: {esc(right)}">
{STYLE}
  <clipPath id="cp"><rect width="{W}" height="{H}" rx="4"/></clipPath>
  <g clip-path="url(#cp)">
    <rect width="{lw}" height="{H}" fill="{l_bg}"/>
    <rect x="{lw}" width="{rw}" height="{H}" fill="{r_bg}"/>
    <line x1="{lw}" y1="0" x2="{lw}" y2="{H}" stroke="{bd}" stroke-opacity="0.6" stroke-width="1"/>
  </g>
  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="3.5" fill="none" stroke="{bd}" stroke-opacity="0.75" stroke-width="1"/>
  <text x="{lw / 2:.1f}" y="14.5" text-anchor="middle" class="m" font-size="9.5" font-weight="600" fill="{SUB}">{esc(left)}</text>
  <text x="{lw + rw / 2:.1f}" y="14.5" text-anchor="middle" class="s" font-size="10.5" font-weight="600" fill="{r_tx}">{esc(right)}</text>
</svg>
"""
        (NAV / f"{name}.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    spec = load_dashboard_spec()
    make_hero(spec)
    make_badges(spec)
    make_nav_pills()
    chart_minimax(spec)
    chart_wan22(spec)
    chart_imagegen(spec)
    chart_pareto(spec)
    chart_upscalers(spec)
    generated = [ASSETS / "hero-banner.svg", *sorted(DASH.glob("*.svg")), *sorted(NAV.glob("*.svg"))]
    for f in generated:
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
