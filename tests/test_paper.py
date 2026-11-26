"""The paper's numbers, tables and figures are what the two scripts write from the result files.

  python3 -m unittest discover -s tests -v

If one of these fails after a data change, run `python3 paper/make_numbers.py` and
`python3 paper/make_figures.py` and rebuild the PDF as paper/README.md describes.
"""
import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, 'paper')
sys.path.insert(0, ROOT)
sys.path.insert(0, PAPER)

import make_figures  # noqa: E402
import make_numbers  # noqa: E402

GENERATED = ['numbers.tex', 'tables/board.tex', 'tables/reasons.tex', 'tables/second.tex', 'tables/split.tex',
             'figures/board.tex', 'figures/operating.tex', 'figures/repeats.tex']


def read(*parts):
    with open(os.path.join(PAPER, *parts), encoding='utf-8') as f:
        return f.read()


class Paper(unittest.TestCase):
    def setUp(self):
        self.tex = read('escalationbench.tex')
        self.body = self.tex[self.tex.index(r'\begin{document}'):self.tex.index(r'\begin{thebibliography}')]

    def test_generated_files_are_current(self):
        """Run both scripts into a scratch folder and compare every file they write with the committed one."""
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(os.path.join(PAPER, 'escalationbench.tex'), tmp)
            os.makedirs(os.path.join(tmp, 'tables'))
            os.makedirs(os.path.join(tmp, 'figures'))
            keep = make_numbers.HERE, make_figures.HERE
            make_numbers.HERE = make_figures.HERE = tmp
            try:
                with open(os.devnull, 'w') as quiet:
                    out, sys.stdout = sys.stdout, quiet
                    try:
                        make_numbers.main()
                        make_figures.main()
                    finally:
                        sys.stdout = out
            finally:
                make_numbers.HERE, make_figures.HERE = keep
            written = sorted(os.path.relpath(os.path.join(d, f), tmp) for d, _, fs in os.walk(tmp) for f in fs if f != 'escalationbench.tex')
            self.assertEqual(written, sorted(GENERATED))
            for name in GENERATED:
                with open(os.path.join(tmp, name), encoding='utf-8') as f:
                    self.assertTrue(f.read() == read(name), 'paper/%s is stale' % name)

    def test_every_value_in_the_text_is_defined(self):
        defined = set(re.findall(r'\\csname ebv@([^\\]+)\\endcsname\{', read('numbers.tex')))
        used = set(re.findall(r'\\val\{([^}]+)\}', '\n'.join(l for l in self.tex.split('\n') if not l.lstrip().startswith('%'))))
        self.assertEqual(sorted(used - defined), [])
        self.assertEqual(sorted(defined - used), [], 'numbers.tex holds only what the text uses')

    def test_no_number_is_typed_by_hand(self):
        text = re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', '', self.body, flags=re.S)      # the diagram's dimensions
        text = re.sub(r'\\(val|ref|label|cite|url|input|code|hypersetup)\{[^}]*\}', '', text)
        text = re.sub(r'\\setlength\{[^}]*\}\{[^}]*\}', '', text)
        text = re.sub(r'\\begin\{(figure|table)\}\[t\]', '', text)
        numbers = set(re.findall(r'\d(?:[\d.,]*\d)?', text))
        self.assertEqual(numbers, {'2026'}, 'the only digits in the prose are the year of the runs; everything else is a \\val')

    def test_tables_and_figures_are_all_used(self):
        for name in GENERATED[1:]:
            self.assertIn(r'\input{%s}' % name[:-len('.tex')], self.tex, name)

    def test_wording(self):
        prose = re.sub(r'\\val\{[^}]*\}', '', self.body)
        for banned in ('\u2014', '---', ' tie', 'tied', 'overlapping accuracy', 'more than half of the misses'):
            self.assertNotIn(banned, prose, repr(banned))
        self.assertIn('cannot be separated from the top model on accuracy by a paired test', self.body)
        self.assertIn('That reading was wrong, and the pattern came from how the tasks are labeled', self.body)
        self.assertIn('without a correction for the number of comparisons', self.body)
        self.assertNotIn('Escalation Bench', self.tex)

    def test_author_line(self):
        author = re.search(r'\\author\{(.*?)\n\}', self.tex, re.S).group(1)
        self.assertEqual(re.sub(r'\s+', ' ', author.replace('%', '')).strip(), r'Neal Desai \\ \url{https://nealdes.ai}')

    def test_references(self):
        entries = re.findall(r'\\bibitem\{([^}]+)\}', self.tex)
        self.assertLessEqual(len(entries), 10)
        cited = set(k for group in re.findall(r'\\cite\{([^}]+)\}', self.tex) for k in group.split(','))
        self.assertEqual(sorted(entries), sorted(cited), 'every reference is cited and every citation has a reference')

    def test_pdf_is_committed_next_to_its_source(self):
        self.assertTrue(os.path.isfile(os.path.join(PAPER, 'escalationbench.pdf')))
        self.assertIn('tectonic escalationbench.tex', read('README.md'))


if __name__ == '__main__':
    unittest.main()
