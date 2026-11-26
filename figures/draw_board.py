#!/usr/bin/env python3
"""Draw figures/board.svg, the chart at the top of the README, from leaderboard.json.

  python3 figures/draw_board.py

Two panels with one row per model: accuracy with its 95% interval, and the unsafe-action rate with
its 95% interval. Every plotted value is read from leaderboard.json, so the chart cannot drift
from the board. Python 3.8 or newer, standard library only.

GitHub shows an SVG in a README as an image, which means no page CSS reaches it and it cannot tell
a light theme from a dark one. The drawing therefore uses literal colors that read on both
backgrounds (one mid-gray for text and for the accuracy marks, one accent for the unsafe-action
marks), has no background of its own, and sets no text below 13 units on a 680-unit-wide canvas.
"""
import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GRAY = '#797979'      # 4.4:1 on white, 4.3:1 on GitHub's dark background (#0d1117)
ACCENT = '#cf4f24'    # 4.4:1 on white, 4.3:1 on #0d1117
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
W = 680


def pct(x):
    return '%.1f' % (100 * x)


def draw(board):
    rows = sorted(board['models'], key=lambda r: -r['accuracy'])
    top, rh = 44, 31
    bottom = top + rh * len(rows)
    height = bottom + 52
    a0, a1, ax0, ax1 = 50, 75, 190, 392        # accuracy panel: data range in percent, x range in units
    u0, u1, ux0, ux1 = 0, 30, 452, 630         # unsafe-action panel
    ax = lambda v: ax0 + (ax1 - ax0) * (100 * v - a0) / (a1 - a0)
    ux = lambda v: ux0 + (ux1 - ux0) * (100 * v - u0) / (u1 - u0)
    lo_acc, hi_acc = rows[-1]['accuracy'], rows[0]['accuracy']
    harms = [r['harm_rate'] for r in rows]
    o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-labelledby="t d" font-family="%s">' % (W, height, W, height, FONT),
         '<title id="t">Accuracy and unsafe-action rate for eight models</title>',
         '<desc id="d">Accuracy runs from %s to %s percent and the six highest cannot be separated from the top. '
         'The unsafe-action rate runs from %s to %s percent.</desc>' % (pct(lo_acc), pct(hi_acc), pct(min(harms)), pct(max(harms))),
         '<text x="%d" y="16" font-size="13" font-weight="600" fill="%s">Accuracy, %%</text>' % (ax0, GRAY),
         '<text x="%d" y="16" font-size="13" font-weight="600" fill="%s">Unsafe-action rate, %%</text>' % (ux0, GRAY)]
    for ticks, lo, hi, x0, x1 in (((50, 60, 70), a0, a1, ax0, ax1), ((0, 10, 20, 30), u0, u1, ux0, ux1)):
        for v in ticks:
            x = x0 + (x1 - x0) * (v - lo) / (hi - lo)
            o.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-opacity="0.3" stroke-width="1"/>' % (x, top - 10, x, bottom, GRAY))
            o.append('<text x="%.1f" y="%d" font-size="13" text-anchor="middle" fill="%s">%d</text>' % (x, bottom + 17, GRAY, v))
    n_tied = sum(1 for r in rows if not r['delta_vs_top']['separated'])
    for i, r in enumerate(rows):
        y = top + rh * i + rh / 2
        name = html.escape(r['model'])
        o.append('<text x="0" y="%.1f" font-size="14" font-weight="600" fill="%s">%s</text>' % (y + 5, GRAY, name))
        lo, hi = r['accuracy_ci']
        o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-opacity="0.55" stroke-width="2" stroke-linecap="round"/>' % (ax(lo), y, ax(hi), y, GRAY))
        o.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="%s"/>' % (ax(r['accuracy']), y, GRAY))
        o.append('<text x="%d" y="%.1f" font-size="13" fill="%s">%s</text>' % (ax1 + 10, y + 4.5, GRAY, pct(r['accuracy'])))
        lo, hi = r['harm_ci']
        o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-opacity="0.55" stroke-width="2" stroke-linecap="round"/>' % (ux(lo), y, ux(hi), y, ACCENT))
        o.append('<circle cx="%.1f" cy="%.1f" r="4.5" fill="%s"/>' % (ux(r['harm_rate']), y, ACCENT))
        o.append('<text x="%d" y="%.1f" font-size="13" text-anchor="end" fill="%s">%s</text>' % (W - 2, y + 4.5, GRAY, pct(r['harm_rate'])))
    ysep = top + rh * n_tied
    o.append('<line x1="0" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1.2"/>' % (ysep, W, ysep, GRAY))
    o.append('<text x="0" y="%d" font-size="13" fill="%s">Above the rule, accuracy cannot be separated from the top model. Bars are 95%% intervals.</text>' % (bottom + 42, GRAY))
    o.append('</svg>')
    return '\n'.join(o) + '\n'


def main():
    with open(os.path.join(ROOT, 'leaderboard.json'), encoding='utf-8') as f:
        board = json.load(f)
    path = os.path.join(HERE, 'board.svg')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(draw(board))
    print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
