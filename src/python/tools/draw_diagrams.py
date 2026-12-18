"""Draws the report's block diagram and work-flow chart with matplotlib.

    PYTHONPATH=src .venv/bin/python tools/draw_diagrams.py

Writes results/diagrams/architecture.png and results/diagrams/workflow.png.
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon

OUT = "results/diagrams"
BLUE, GREEN, ORANGE, GREY, INK = '#DCE8F7', '#DFF2E1', '#FCE9D2', '#EEEEEE', '#1F2A44'


def box(ax, x, y, w, h, text, fc=BLUE, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=INK, lw=1.3))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal')


def summer(ax, x, y, signs, r=0.22):
    ax.add_patch(Circle((x, y), r, fc='white', ec=INK, lw=1.3))
    ax.text(x, y, 'Σ', ha='center', va='center', fontsize=11, color=INK)
    for (dx, dy), s in signs:
        ax.text(x + dx, y + dy, s, ha='center', va='center', fontsize=10, color=INK, fontweight='bold')


def arrow(ax, pts, text=None, tpos=0.5, toff=(0, 0.16), fs=8.5, style='-|>'):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=INK, lw=1.2)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, mutation_scale=12, color=INK, lw=1.2))
    if text:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        ax.text(x0 + (x1 - x0) * tpos + toff[0], y0 + (y1 - y0) * tpos + toff[1], text,
                ha='center', va='center', fontsize=fs, color=INK)


def label(ax, x, y, text, fs=9, ha='center'):
    """Signal label on a white background so lines never run through it."""
    ax.text(x, y, text, ha=ha, va='center', fontsize=fs, color=INK,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none'), zorder=6)


def tbox(ax, x, y, w, h, lines, fc=BLUE, ec=INK, lw=1.3, fs=9, title=None, title_color=INK, gap=0.27):
    """Rounded box with a bold title and one text line per entry (mathtext allowed), centred vertically."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    rows = ([(title, True)] if title else []) + [(t, False) for t in lines]
    y0 = y + gap * (len(rows) - 1) / 2
    for k, (t, bold) in enumerate(rows):
        ax.text(x, y0 - k * gap, t, ha='center', va='center', fontsize=fs + (0.5 if bold else 0),
                color=title_color if bold else INK, fontweight='bold' if bold else 'normal')


def architecture():
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
    fig, ax = plt.subplots(figsize=(15.5, 8.6))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(-0.5, 8.6)
    ax.axis('off')

    # ---------------------------------------------------------------- supervisory layer
    ax.add_patch(FancyBboxPatch((0.2, 4.35), 15.1, 4.05, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc='#F7F9FC', ec='#8A99B5', lw=1, ls='--'))
    ax.text(0.4, 8.15, 'Supervisory layer (state-space estimation and scheduling)', fontsize=10.5, color='#55627A',
            style='italic')
    tbox(ax, 1.45, 6.6, 2.2, 1.05, ['$d,\\ \\Delta v$', '(noise, ghosts, dropouts)'], ORANGE,
         title='Radar 20 Hz', fs=8.8)
    tbox(ax, 1.45, 5.0, 2.2, 1.05, ['$v_p,\\ a_p$', '(delay $\\theta$, loss)'], ORANGE, title='V2V 10 Hz', fs=8.8)
    # the radar gate: the only block that differs between FG and BMG
    tbox(ax, 4.75, 6.5, 3.3, 1.5,
         ['FG:   $\\nu^2 \\leq \\gamma\\, S_{dd}$',
          'BMG:  $\\nu \\geq -\\sqrt{\\gamma S_{dd}} - b_{close}$',
          '          $\\nu \\leq\\ \\ \\sqrt{\\gamma S_{dd}} + b_{open}$'],
         fc='#FDECEA', ec='#C0392B', lw=2.0, title='Radar gate (accept / reject)', title_color='#C0392B',
         fs=8.8, gap=0.33)
    tbox(ax, 8.25, 5.75, 2.4, 1.75, ['$\\hat{z} = [d,\\ v_p,\\ a_p],\\ P$', 'packet age, delay $\\theta$'], BLUE,
         title='Kalman observer', fs=9, gap=0.34)
    tbox(ax, 11.65, 6.85, 2.9, 0.95, ['$h = \\max(h_C,\\ h_{min}(\\theta + \\mathrm{age}))$'], GREEN,
         title='Headway schedule', fs=8.8, gap=0.34)
    tbox(ax, 11.65, 5.0, 2.9, 0.95, ['$\\delta = z_\\varepsilon\\,(\\sigma_{gap} - \\sigma_{nom})^+$'], GREEN,
         title='Risk margin', fs=8.8, gap=0.34)
    tbox(ax, 14.3, 5.9, 1.65, 1.15, ['$d_{ref} =$', '$r + h\\,v_i + \\delta$'], GREEN, title='Reference', fs=8.8,
         gap=0.3)

    arrow(ax, [(2.55, 6.6), (3.1, 6.6)])
    arrow(ax, [(6.4, 6.3), (7.05, 6.3)])
    arrow(ax, [(2.55, 5.0), (7.05, 5.0)])
    label(ax, 4.75, 5.0, '$v_p,\\ a_p,\\ \\theta$')
    # observer prediction feeds the gate
    arrow(ax, [(8.25, 6.625), (8.25, 7.75), (4.75, 7.75), (4.75, 7.25)])
    label(ax, 6.5, 7.75, 'prediction $\\nu$, $S_{dd}$, packet age, $a_0$')
    arrow(ax, [(9.45, 6.3), (10.2, 6.75)])
    label(ax, 9.75, 6.85, '$\\theta$ + age')
    arrow(ax, [(9.45, 5.4), (10.2, 5.05)])
    label(ax, 9.75, 4.95, '$P$')
    arrow(ax, [(13.1, 6.85), (13.48, 6.4)])
    arrow(ax, [(13.1, 5.0), (13.48, 5.4)])

    # ---------------------------------------------------------------- control loop
    ax.text(2.0, 3.95, 'Control loop (classical CACC: lead-lag feedback + V2V feedforward)', fontsize=10.5,
            color='#55627A', style='italic')
    summer(ax, 3.3, 2.3, [((-0.38, 0.26), '+'), ((0.36, -0.4), '−')])
    tbox(ax, 5.6, 2.3, 2.6, 1.05, ['$K(s) = 10\\,\\dfrac{(s+1.5)(s+0.1)}{(s+7.5)(s+0.02)}$'], BLUE,
         title='Lead-lag', fs=8.8, gap=0.42)
    tbox(ax, 5.6, 3.45, 2.6, 0.7, ['$F(s) = \\dfrac{1}{1 + h s}$'], BLUE, fs=9)
    summer(ax, 8.0, 2.3, [((-0.4, 0.26), '+'), ((0.36, 0.42), '+')])
    tbox(ax, 9.8, 2.3, 1.75, 0.85, ['$[-6,\\ 3]$ m/s$^2$'], GREY, title='Saturation', fs=8.8, gap=0.3)
    tbox(ax, 12.25, 2.3, 2.3, 1.05, ['$G(s) = \\dfrac{1}{s^2(\\tau s + 1)}$'], BLUE, title='Vehicle', fs=9,
         gap=0.42)
    tbox(ax, 3.3, 0.6, 2.8, 0.75, ['Gap estimate $\\hat{d}$ (observer)'], GREY, fs=9)

    arrow(ax, [(14.3, 5.32), (14.3, 4.2), (1.7, 4.2), (1.7, 2.3), (3.08, 2.3)])
    label(ax, 14.3, 4.6, '$d_{ref}$')
    arrow(ax, [(3.52, 2.3), (4.3, 2.3)])
    label(ax, 3.92, 2.58, '$e$')
    arrow(ax, [(6.9, 2.3), (7.78, 2.3)])
    arrow(ax, [(1.7, 3.45), (4.3, 3.45)])
    label(ax, 3.0, 3.7, '$a_{i-1}$ from V2V (held)')
    arrow(ax, [(6.9, 3.45), (8.0, 3.45), (8.0, 2.52)])
    arrow(ax, [(8.22, 2.3), (8.92, 2.3)])
    label(ax, 8.57, 2.58, '$u$')
    arrow(ax, [(10.68, 2.3), (11.1, 2.3)])
    arrow(ax, [(13.4, 2.3), (14.9, 2.3)])
    label(ax, 14.05, 2.58, '$p_i$')
    arrow(ax, [(14.5, 2.3), (14.5, 0.6), (4.7, 0.6)])
    label(ax, 9.6, 0.6, 'radar gap and own speed')
    arrow(ax, [(3.3, 0.975), (3.3, 2.08)])

    ax.text(7.75, -0.3, 'Emergency override: full brake if $\\hat{d} - z_\\varepsilon\\,\\sigma_{gap} < d_{stop}$.'
            '     FG and BMG differ only in the radar gate (red).     C3 = this loop with $h$ fixed, '
            '$\\delta = 0$ and no observer.', fontsize=9, color='#55627A', ha='center')
    fig.savefig(f"{OUT}/architecture.png", dpi=250, bbox_inches='tight')
    plt.close(fig)


def workflow():
    steps = [
        ("Base paper study\n(model, PID/LQR parameters, limitations)", GREY),
        ("Design model\nG(s) = 1/(s²(τs+1)), error-state model", BLUE),
        ("Analysis\nerror constants, Routh-Hurwitz, root locus,\nBode, |Γ(jω)|, controllability/observability", BLUE),
        ("Controller design\nC1 PID, C2 lead-lag, C3 CACC,\nC4 observer-LQR, C5 loss-adaptive, C6 CASH-R", GREEN),
        ("h_min(θ) table from |Γ_CACC(jω)| ≤ 1", GREEN),
        ("Nonlinear truth model\nheterogeneous vehicles, radar faults, V2V delay/loss", ORANGE),
        ("Tests T1-T9 and 200-seed Monte Carlo\n(paired seeds, held-out evaluation seeds)", ORANGE),
        ("Results: safety vs road-capacity trade-off,\nablations, limitations", GREY),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 11))
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 11)
    ax.axis('off')
    ys = [10.2 - i * 1.32 for i in range(len(steps))]
    for (t, c), y in zip(steps, ys):
        box(ax, 3.75, y, 5.6, 0.95, t, c, fs=9.5)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, [(3.75, y0 - 0.48), (3.75, y1 + 0.48)])
    # feedback arrow: results drive redesign
    arrow(ax, [(6.55, ys[6]), (7.2, ys[6]), (7.2, ys[3]), (6.55, ys[3])])
    ax.text(7.32, (ys[3] + ys[6]) / 2, 'redesign on\nfailure', fontsize=8.5, color=INK, rotation=90, va='center')
    fig.savefig(f"{OUT}/workflow.png", dpi=250, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    architecture()
    workflow()
    print(f"Wrote {OUT}/architecture.png and {OUT}/workflow.png")
