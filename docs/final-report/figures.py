"""Draw the final report's figures as inline SVG.

    python3 docs/final-report/figures.py      # rewrites the two figure blocks in report.html

Data: `cloud/scripts/demo.sh 11` on the local k3d cluster, 2026-12-09 (8 workers, 90 s,
5,832 requests, 0 failed). Seconds are measured from the start of the load. The scale-in
samples were taken after the load ended at t = 90 s, so 93 s is added to their times.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).parent
LOAD_END = 90
OUT = [  # (t, app CPU % of request, Ready replicas) while the load runs
    (0, 38, 3), (10, 9, 3), (21, 216, 3), (31, 335, 5), (41, 335, 6), (52, 243, 6),
    (62, 217, 6), (72, 217, 6), (83, 193, 6),
]
IN = [  # the same after the load stopped, t relative to the end of the load run
    (0, 211, 6), (15, 80, 6), (31, 25, 6), (46, 13, 6), (61, 25, 6), (77, 16, 5),
    (92, 33, 5), (107, 11, 4), (123, 23, 4), (138, 20, 3),
]
SAMPLES = OUT + [(t + 93, c, r) for t, c, r in IN]

INK, MUTED, GRID, SERIES, BAND = "#191919", "#666666", "#e3e3e3", "#257de0", "#e6ecf4"
W, PAD_L, PAD_R = 520, 44, 10
T_MAX = 240


def x(t: float) -> float:
    return PAD_L + (W - PAD_L - PAD_R) * t / T_MAX


def panel(title: str, y0: float, h: float, vmax: float, ticks: list[float],
          points: list[tuple[float, float]], step: bool, target: float | None,
          fmt) -> str:
    def y(v: float) -> float:
        return y0 + h - h * v / vmax

    parts = [f'<text x="{PAD_L}" y="{y0 - 8}" class="t">{title}</text>',
             f'<rect x="{x(0):.1f}" y="{y0}" width="{x(LOAD_END) - x(0):.1f}" height="{h}" fill="{BAND}"/>']
    for v in ticks:
        parts.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        parts.append(f'<text x="{PAD_L - 6}" y="{y(v) + 3.5:.1f}" class="a" text-anchor="end">{fmt(v)}</text>')
    if target is not None:
        parts.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(target):.1f}" y2="{y(target):.1f}" '
                     f'stroke="{MUTED}" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{W - PAD_R}" y="{y(target) - 4:.1f}" class="a" text-anchor="end">'
                     f'target 80%</text>')
    d = []
    for i, (t, v) in enumerate(points):
        if i == 0:
            d.append(f"M{x(t):.1f},{y(v):.1f}")
        elif step:
            d.append(f"H{x(t):.1f}V{y(v):.1f}")
        else:
            d.append(f"L{x(t):.1f},{y(v):.1f}")
    if step:
        d.append(f"H{x(T_MAX):.1f}")
    parts.append(f'<path d="{"".join(d)}" fill="none" stroke="{SERIES}" stroke-width="2" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
    for t, v in points:
        parts.append(f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="2.5" fill="{SERIES}" '
                     f'stroke="#fff" stroke-width="1.5"/>')
    return "\n".join(parts)


def scaling_chart() -> str:
    h1, h2 = 70, 90
    top1, top2 = 26, 26 + h1 + 44
    bottom = top2 + h2
    rep = panel("Ready inference replicas", top1, h1, 6, [0, 3, 6],
                [(t, r) for t, _, r in SAMPLES], True, None, lambda v: f"{v:.0f}")
    cpu = panel("App container CPU, % of its 50m request (average over replicas)", top2, h2, 350,
                [0, 100, 200, 300], [(t, c) for t, c, _ in SAMPLES], False, 80,
                lambda v: f"{v:.0f}%")
    axis = [f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{bottom}" y2="{bottom}" stroke="{MUTED}"/>']
    for t in range(0, T_MAX + 1, 30):
        axis.append(f'<text x="{x(t):.1f}" y="{bottom + 14}" class="a" text-anchor="middle">{t}</text>')
    axis.append(f'<text x="{(PAD_L + W - PAD_R) / 2:.1f}" y="{bottom + 28}" class="a" '
                f'text-anchor="middle">seconds since the load started</text>')
    note = (f'<text x="{x(LOAD_END / 2):.1f}" y="{top1 + h1 - 6}" class="a" text-anchor="middle">'
            f'load running: 8 workers, 64 req/s</text>'
            f'<text x="{x(LOAD_END) + 6:.1f}" y="{top2 + 12}" class="a">load stopped at t = 90 s</text>')
    total_h = bottom + 34
    return (f'<svg viewBox="0 0 {W} {total_h}" width="100%" role="img" '
            f'aria-label="Ready replicas rise from 3 to 6 within about 40 seconds of load and return to 3 '
            f'about 140 seconds after it stops; app CPU peaks at 335 percent of request">'
            f'<style>.t{{font:600 11px Helvetica,Arial,sans-serif;fill:{INK}}}'
            f'.a{{font:10px Helvetica,Arial,sans-serif;fill:{MUTED}}}</style>'
            f'{rep}{cpu}{"".join(axis)}{note}</svg>')


def box(x0, y0, w, h, title, lines, dashed=False, fill="#ffffff"):
    dash = ' stroke-dasharray="5 3"' if dashed else ""
    out = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{INK}" '
           f'stroke-width="1.1"{dash}/>',
           f'<text x="{x0 + w / 2}" y="{y0 + 16}" class="b" text-anchor="middle">{title}</text>']
    for i, line in enumerate(lines):
        out.append(f'<text x="{x0 + w / 2}" y="{y0 + 30 + 13 * i}" class="s" text-anchor="middle">{line}</text>')
    return "\n".join(out)


def line(points, label="", lx=0, ly=0, dashed=False, anchor="middle", head=True):
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    mark = ' marker-end="url(#ah)"' if head else ""
    pts = " ".join(f"{a},{b}" for a, b in points)
    out = f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="1.1"{mark}{dash}/>'
    if label:
        out += f'<text x="{lx}" y="{ly}" class="s" text-anchor="{anchor}">{label}</text>'
    return out


def architecture() -> str:
    parts = [
        # namespace boundary; metrics-server and the NFS export sit outside it
        f'<rect x="112" y="2" width="406" height="420" rx="8" fill="#fafafa" stroke="{MUTED}" stroke-dasharray="6 4"/>',
        f'<text x="122" y="18" class="b">namespace gridiron</text>',
        f'<text x="122" y="31" class="s">Pod Security restricted · default-deny NetworkPolicy</text>',
        box(2, 62, 92, 46, "Client", ["X-API-Key header"]),
        box(124, 52, 122, 60, "preprocess", ["1 replica · Guaranteed", "key check, validate"]),
        box(124, 128, 122, 46, "Secret", ["gridiron-api-key"], dashed=True),
        box(124, 196, 122, 46, "HPA inference", ["3–6 · app CPU 80%"], fill="#f4f8fd"),
        box(2, 196, 92, 46, "metrics-server", ["CPU samples"], dashed=True),
        f'<rect x="290" y="42" width="222" height="168" rx="7" fill="#ffffff" stroke="{INK}" stroke-width="1.1"/>',
        f'<text x="401" y="59" class="b" text-anchor="middle">inference Pods × 3–6</text>',
        f'<text x="401" y="73" class="s" text-anchor="middle">Burstable · spread across nodes</text>',
        box(304, 82, 194, 46, "metrics-sidecar :8080", ["counts, times; GET /metrics"], fill="#f4f8fd"),
        box(304, 152, 194, 46, "app 127.0.0.1:8001", ["last-4-game average"]),
        line([(401, 128), (401, 150)]),
        f'<text x="406" y="143" class="s">localhost</text>',
        box(326, 252, 150, 60, "storage", ["1 replica · Recreate", "SQLite, one writer"]),
        box(326, 346, 150, 60, "PVC storage-data", ["k3d: local-path, Delete", "FABRIC: NFS PV, Retain"]),
        box(2, 346, 92, 60, "node1 NFS", ["192.168.1.1", "/opt/data"], dashed=True),
        box(124, 290, 130, 46, "backup CronJob", ["every 15 min · keep 12"], fill="#f4f8fd"),
        line([(254, 330), (324, 358)], dashed=True),
        # request paths
        line([(94, 85), (122, 85)]),
        f'<text x="48" y="124" class="s" text-anchor="middle">via NodePort 30080</text>',
        line([(246, 72), (288, 72)]),
        f'<text x="267" y="66" class="s" text-anchor="middle">POST</text>',
        line([(401, 210), (401, 250)], "POST /projections", 407, 234, anchor="start"),
        line([(246, 100), (268, 100), (268, 282), (324, 282)]),
        f'<text x="274" y="300" class="s">GET by id,</text><text x="274" y="313" class="s">list a week</text>',
        line([(401, 312), (401, 344)]),
        line([(326, 376), (96, 376)], "mount", 210, 370),
        # configuration and control
        line([(185, 128), (185, 114)], dashed=True),
        line([(94, 219), (122, 219)], dashed=True),
        line([(246, 219), (288, 200)], "scales", 252, 236, anchor="start", dashed=True),
    ]
    return (f'<svg viewBox="0 0 520 424" width="100%" role="img" aria-label="Data-flow diagram of the '
            f'Gridiron cloud layer">'
            f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>'
            f'<style>.b{{font:600 11.5px Helvetica,Arial,sans-serif;fill:{INK}}}'
            f'.s{{font:10.5px Helvetica,Arial,sans-serif;fill:#333}}</style>'
            + "\n".join(parts) + "</svg>")


def main() -> None:
    page = HERE / "report.html"
    html = page.read_text()
    for name, svg in (("scaling", scaling_chart()), ("architecture", architecture())):
        html = re.sub(rf"<!--fig:{name}-->.*?<!--/fig:{name}-->",
                      lambda _m, n=name, s=svg: f"<!--fig:{n}-->{s}<!--/fig:{n}-->", html, flags=re.S)
    page.write_text(html)


if __name__ == "__main__":
    main()
