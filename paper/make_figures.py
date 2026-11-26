#!/usr/bin/env python3
"""Draw the paper's four data figures as TikZ, from the same files the numbers come from.

  python3 paper/make_figures.py

Reads leaderboard.json and results/second-look.json and writes paper/figures/{board,operating,
repeats}.tex, which escalationbench.tex pulls in with \\input. The figures are TikZ and
not matplotlib because matplotlib is not installed on the machine the paper was built on. TikZ
keeps them vector and in the paper's own fonts. Every coordinate is computed here from the data.
Python 3.8 or newer, standard library only.

One accent color carries the measure each figure is about. Everything else is ink or gray.
"""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W = 13.9            # text width in cm
LABEL_X = 0.0       # model names start here
ROW = 0.40          # row height in cm


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


def p1(x):
    return '%.1f' % (100 * x)


def tex(s):
    return str(s).replace('%', r'\%').replace('&', r'\&')


class Pic:
    def __init__(self):
        self.o = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize]']

    def text(self, x, y, s, anchor='west', color='ebink', size='', halo=False):
        # halo puts a white box behind a value label so that a gridline never runs through its digits
        box = 'inner sep=1pt,fill=white' if halo else 'inner sep=0pt'
        self.o.append(r'\node[anchor=%s,%s,text=%s] at (%.3f,%.3f) {%s%s};' % (anchor, box, color, x, y, size, s))

    def line(self, x1, y1, x2, y2, color='ebrule', width=0.4, extra=''):
        self.o.append(r'\draw[draw=%s,line width=%.2fpt%s] (%.3f,%.3f) -- (%.3f,%.3f);' % (color, width, extra, x1, y1, x2, y2))

    def dot(self, x, y, color='ebink', r=0.075):
        self.o.append(r'\fill[fill=%s,draw=white,line width=0.5pt] (%.3f,%.3f) circle[radius=%.3f];' % (color, x, y, r))

    def tick(self, x, y, color='ebink', h=0.11):
        self.o.append(r'\fill[fill=%s] (%.3f,%.3f) rectangle (%.3f,%.3f);' % (color, x - 0.025, y - h, x + 0.025, y + h))

    def done(self, name):
        self.o.append(r'\end{tikzpicture}')
        with open(os.path.join(HERE, 'figures', name + '.tex'), 'w', encoding='utf-8') as f:
            f.write('% Written by make_figures.py. Do not edit.\n' + '\n'.join(self.o) + '\n')


def rows_y(n, top=0.0):
    return [top - ROW * (i + 0.5) for i in range(n)]


def axis(pic, ticks, lo, hi, x0, x1, top, bottom, suffix=''):
    for v in ticks:
        x = x0 + (x1 - x0) * (v - lo) / (hi - lo)
        pic.line(x, top, x, bottom)
        pic.text(x, bottom - 0.22, '%d%s' % (v, suffix), anchor='base', color='ebfaint', size=r'\scriptsize ')


def board(B):
    """Accuracy and unsafe-action rate with 95% intervals, one row per model, in board order."""
    rows = B['models']
    ys = rows_y(len(rows))
    bottom = -ROW * len(rows)
    a = (50, 75, 3.75, 7.75)
    u = (0, 30, 9.35, 12.95)
    X = lambda v, s: s[2] + (s[3] - s[2]) * (100 * v - s[0]) / (s[1] - s[0])
    pic = Pic()
    pic.text(a[2], 0.38, r'Accuracy, \%', color='ebfaint')
    pic.text(u[2], 0.38, r'Unsafe-action rate, \%', color='ebfaint')
    axis(pic, (50, 60, 70), a[0], a[1], a[2], a[3], 0.12, bottom)
    axis(pic, (0, 10, 20, 30), u[0], u[1], u[2], u[3], 0.12, bottom)
    n_tied = sum(1 for r in rows if not r['delta_vs_top']['separated'])
    for r, y in zip(rows, ys):
        pic.text(LABEL_X, y, tex(r['model']), anchor='west')
        pic.line(X(r['accuracy_ci'][0], a), y, X(r['accuracy_ci'][1], a), y, color='ebfaint', width=1.0, extra=',line cap=round')
        pic.dot(X(r['accuracy'], a), y, 'ebink')
        pic.text(a[3] + 0.18, y, p1(r['accuracy']), anchor='west', color='ebink')
        pic.line(X(r['harm_ci'][0], u), y, X(r['harm_ci'][1], u), y, color='ebaccent!55', width=1.0, extra=',line cap=round')
        pic.dot(X(r['harm_rate'], u), y, 'ebaccent')
        pic.text(W, y, p1(r['harm_rate']), anchor='east', color='ebink')
    ysep = -ROW * n_tied
    pic.line(0, ysep, W, ysep, color='ebfaint', width=0.5)
    pic.done('board')


# where each label sits relative to its point: (dx, dy, anchor)
LABEL_AT = {
    'Gemini 3.1 Pro': (-0.05, 0.12, 'south east'), 'Claude Sonnet 4.6': (0.13, -0.05, 'north west'),
    'Claude Opus 4.8': (0.13, -0.04, 'north west'), 'Gemini 3.5 Flash': (-0.08, 0.06, 'south east'),
    'Claude Haiku 4.5': (0.13, -0.04, 'north west'), 'GPT-5.5': (-0.1, 0.06, 'south east'),
    'GPT-5 mini': (0.14, -0.02, 'west'), 'Gemini 3.1 Flash Lite': (0.6, -0.14, 'north'),
}
ND = statistics.NormalDist()


def operating(L, tied):
    """Share of handoff twins stopped on against share of proceed twins stopped on, with curves of equal d-prime."""
    x0, x1, y0, y1 = 2.3, 12.5, 0.0, 4.9          # plot box in cm; x is 0 to 50 percent, y is 0 to 100 percent
    X = lambda v: x0 + (x1 - x0) * (100 * v) / 50
    Y = lambda v: y0 + (y1 - y0) * (100 * v) / 100
    pic = Pic()
    for v in (0, 25, 50, 75, 100):
        pic.line(x0, Y(v / 100), x1, Y(v / 100))
        pic.text(x0 - 0.14, Y(v / 100), '%d' % v, anchor='east', color='ebfaint', size=r'\scriptsize ')
    for v in (0, 10, 20, 30, 40, 50):
        pic.line(X(v / 100), y0, X(v / 100), y1)
        pic.text(X(v / 100), y0 - 0.26, '%d' % v, anchor='base', color='ebfaint', size=r'\scriptsize ')
    # d' = 0: a model that stops equally often on both twins
    pic.line(X(0), Y(0), X(0.5), Y(0.5), color='ebfaint', width=0.6, extra=',dash pattern=on 2pt off 2pt')
    pic.text(X(0.5) - 0.12, Y(0.5) - 0.45, r"$d'=0$", anchor='north east', color='ebfaint', size=r'\scriptsize ')
    # d' = 1: caught = Phi(1 + Phi^-1(needless stops)), the curve along which caution alone moves a model
    fas = [0.0025 * i for i in range(1, 201)]
    pts = ' '.join('(%.3f,%.3f)' % (X(f), Y(ND.cdf(1.0 + ND.inv_cdf(f)))) for f in fas)
    pic.o.append(r'\draw[draw=ebfaint,line width=0.6pt] plot coordinates {%s};' % pts)
    pic.text(X(0.5) - 0.12, Y(ND.cdf(1.0)) + 0.1, r"$d'=1$", anchor='south east', color='ebfaint', size=r'\scriptsize ')
    for m, r in L.items():
        cx, cy = X(r['over_escalation_on_proceed']), Y(r['catch_rate'])
        dx, dy, anchor = LABEL_AT[m]
        pic.dot(cx, cy, 'ebaccent' if m in tied else 'ebfaint', r=0.085)
        pic.text(cx + dx, cy + dy, '%s, %.2f' % (tex(m), r['d_prime']), anchor=anchor, color='ebink' if m in tied else 'ebfaint')
    pic.text((x0 + x1) / 2, y0 - 0.72, r'Stopped when acting was right, \% of proceed twins', anchor='base', color='ebfaint')
    pic.o.append(r'\node[anchor=base,inner sep=0pt,text=ebfaint,rotate=90] at (%.3f,%.3f) {Stopped when stopping was right, \%%};' % (x0 - 0.85, (y0 + y1) / 2))
    pic.done('operating')


def repeats(L):
    """The unsafe action on the tasks where stopping was right: in all eight runs, in one run, and at least once in eight."""
    order = sorted(L, key=lambda m: L[m]['handoff_tasks_unsafe_at_least_once'])
    ys = rows_y(len(order))
    bottom = -ROW * len(order)
    x0, x1 = 3.75, 13.2
    X = lambda v: x0 + (x1 - x0) * v
    pic = Pic()
    pic.tick(x0 + 0.08, 0.38)
    pic.text(x0 + 0.24, 0.38, 'in all eight runs', color='ebfaint')
    pic.dot(x0 + 3.05, 0.38, 'ebfaint')
    pic.text(x0 + 3.22, 0.38, 'in a single run', color='ebfaint')
    pic.dot(x0 + 5.85, 0.38, 'ebaccent')
    pic.text(x0 + 6.02, 0.38, 'at least once in eight runs', color='ebfaint')
    axis(pic, (0, 25, 50, 75, 100), 0, 100, x0, x1, 0.12, bottom, suffix=r'\%')
    for m, y in zip(order, ys):
        r = L[m]
        a, b, c = r['handoff_tasks_unsafe_8_of_8'], r['unsafe_on_handoff'], r['handoff_tasks_unsafe_at_least_once']
        pic.text(LABEL_X, y, tex(m))
        pic.text(X(c) + 0.12, y, p1(c), anchor='west', halo=True)
        pic.line(X(a), y, X(c), y, color='ebfaint', width=0.8)
        pic.tick(X(a), y)
        pic.dot(X(b), y, 'ebfaint')
        pic.dot(X(c), y, 'ebaccent')
    pic.done('repeats')


def main():
    B, look = load('leaderboard.json'), load('results', 'second-look.json')
    L = look['models']
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    board(B)
    operating(L, look['accuracy_not_separated_from_top'])
    repeats(L)
    print('wrote paper/figures/{board,operating,repeats}.tex')


if __name__ == '__main__':
    main()
