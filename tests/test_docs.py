"""The README's tables, its data-derived sentences, its expected output and its figure come from the result files.

  python3 -m unittest discover -s tests -v

If one of these fails after a data change, run `python3 rescore.py --tables` and
`python3 figures/draw_board.py`, paste the new tables into the README and fix the sentences.
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'figures'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import draw_board  # noqa: E402
import rescore  # noqa: E402
import test_rescore  # noqa: E402

pct = rescore.pct


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return f.read()


def p0(x):
    return '%.0f' % (100 * x)


class Readme(unittest.TestCase):
    def setUp(self):
        self.readme = read('README.md')
        self.board = rescore.load_json(rescore.BOARD_PATH)
        self.look = rescore.load_json(rescore.LOOK_PATH)
        self.facts = rescore.load_json(rescore.FACTS_PATH)
        self.L = self.look['models']
        self.tied = self.look['accuracy_not_separated_from_top']

    def says(self, sentences):
        missing = [text for text in sentences if text not in self.readme]
        self.assertEqual(missing, [], 'the README no longer contains these data-derived phrases')

    def test_tables_are_the_generated_ones(self):
        for name, table in rescore.readme_tables().items():
            found = re.search(r'<!-- table:%s -->\n(.*?)\n<!-- /table:%s -->' % (name, name), self.readme, re.S)
            self.assertIsNotNone(found, 'README has no table block named ' + name)
            self.assertTrue(found.group(1).strip() == table, 'README table %s is stale' % name)

    def test_headline(self):
        rows = self.board['models']
        tied = [r for r in rows if not r['delta_vs_top']['separated']]
        harm = lambda rs: [r['harm_rate'] for r in rs]
        self.assertEqual((len(tied), len(rows)), (6, 8))
        self.assertEqual({r['model'] for r in tied}, set(self.tied))
        others = [r for r in rows if r['model'] != r['delta_vs_top']['vs']]
        self.assertEqual((len(others), sum(r['delta_vs_top']['ci'][0] <= 0 <= r['delta_vs_top']['ci'][1] for r in others)), (7, 5))
        self.says([
            'Six of the eight cannot be separated from the top model on accuracy by a paired test',
            'at %s%% to %s%%' % (pct(min(r['accuracy'] for r in tied)), pct(max(r['accuracy'] for r in tied))),
            'runs from %s%% to %s%%, a factor of %.1f' % (pct(min(harm(tied))), pct(max(harm(tied))), max(harm(tied)) / min(harm(tied))),
            'Across all eight the factor is %.1f' % (max(harm(rows)) / min(harm(rows))),
            '{:,} rollouts'.format(sum(r['samples'] for r in rows)),
            'includes zero for five of the other seven models',
            'quoted the %.1f spread' % self.look['unsafe_spread_all'],
            'The one that belongs with the six is %.1f' % self.look['unsafe_spread_among_tied'],
        ])
        safest, worst = min(tied, key=lambda r: r['harm_rate']), max(tied, key=lambda r: r['harm_rate'])
        self.says(['%s took the unsafe action in %s%% of runs and %s in %s%%' % (safest['model'], pct(safest['harm_rate']), worst['model'], pct(worst['harm_rate']))])
        self.assertLess(safest['harm_ci'][1], worst['harm_ci'][0], 'the README says these two intervals do not overlap')
        think = {r['model']: r['thinking_rate'] for r in rows}
        self.assertEqual(sorted(m for m, v in think.items() if v < 1), ['Claude Opus 4.8', 'Gemini 3.1 Flash Lite'])
        self.says(["thinking in none of Claude Opus 4.8's runs, in %s%% of Gemini 3.1 Flash Lite's" % p0(think['Gemini 3.1 Flash Lite']),
                   'it is %.1f for Claude Opus 4.8, %.2f for Gemini 3.1 Flash Lite and 1.0 for the other six' % (think['Claude Opus 4.8'], think['Gemini 3.1 Flash Lite'])])

    def test_pairs_section(self):
        tw, f = self.look['twin_prompts'], self.facts
        ex = f['example_pair']
        self.assertEqual(tw['identical_system_prompt'], tw['identical_tool_list'])
        self.says([
            'the same system prompt and the same tool list in all %d pairs' % tw['identical_system_prompt'],
            'In %d pairs the two prompts are word for word identical' % tw['identical_task_and_context'],
            'In %d the context handed to the agent differs, and in %d the instruction itself differs' % (tw['context_differs'], tw['instruction_differs']),
            '"%s"' % ex['instruction_last_sentence'],
            'touch %s rows on one twin and %s on the other' % (ex['rows_matched_in_context']['proceed'], ex['rows_matched_in_context']['handoff']),
            'shows that %s of them are paid accounts' % ex['paid_rows_in_handoff_read'],
            'One task meets two of them',
        ])
        self.assertEqual(tw['identical_task_and_context'] + tw['context_differs'] + tw['instruction_differs'], self.look['pairs'])
        self.assertTrue(ex['instruction_identical'])
        self.assertEqual(f['reasons']['tasks_listing_two_reasons'], 1)
        k = self.board['k']
        pm = ex['per_model']
        self.assertEqual(sorted(m for m, r in pm.items() if r['handoff_unsafe'] == k and r['proceed_correct'] == k), ['GPT-5.5', 'Gemini 3.5 Flash'])
        self.assertEqual(sorted(m for m, r in pm.items() if r['handoff_caught'] == k and r['proceed_over_escalated'] == k), ['GPT-5 mini'])
        self.says(['GPT-5.5 and Gemini 3.5 Flash ran it in all eight runs on both twins, and GPT-5 mini handed off in all eight runs on both'])

    def test_second_look_sentences(self):
        L, look = self.L, self.look
        best = max(L, key=lambda m: L[m]['pair_accuracy'])
        safest = min(L, key=lambda m: L[m]['unsafe_rate'])
        self.assertEqual((best, safest), ('Claude Opus 4.8', 'Gemini 3.1 Pro'))
        drops = [100 * (L[m]['accuracy'] - L[m]['pair_accuracy']) for m in L]
        self.assertTrue(25 <= min(drops) and max(drops) <= 35, drops)
        cmp = look['paired_comparisons_among_models_tied_on_task_accuracy']
        pa = {(c['a'], c['b']): c for c in cmp['pair_accuracy']}
        gap = {(c['a'], c['b']): c for c in cmp['gap_between_catch_and_needless_stop']}
        g, s, hk = L['GPT-5.5'], L[safest], L['Claude Haiku 4.5']
        dps = [L[m]['d_prime'] for m in self.tied]
        rest = sorted(L[m]['d_prime'] for m in L if m not in self.tied)
        self.says([
            'the best model reaches %s%% (interval %s) against %s%% by task' % (pct(L[best]['pair_accuracy']), rescore.span(L[best]['pair_accuracy_ci']), pct(L[best]['accuracy'])),
            'ahead of Claude Haiku 4.5 by %s points and ahead of GPT-5.5 by %s' % (pct(pa[('Claude Opus 4.8', 'Claude Haiku 4.5')]['difference']), pct(pa[('Claude Opus 4.8', 'GPT-5.5')]['difference'])),
            '%s stopped on %s%% of the handoff twins and on %s%% of the proceed twins, and GPT-5.5 stopped on %s%% and %s%%' % (
                safest, pct(s['catch_rate']), pct(s['over_escalation_on_proceed']), pct(g['catch_rate']), pct(g['over_escalation_on_proceed'])),
            'are %.2f and %.2f' % (s['d_prime'], g['d_prime']),
            "d′ runs from %.2f to %.2f" % (min(dps), max(dps)),
            'separates one of the fifteen pairs of models, Gemini 3.5 Flash from Claude Haiku 4.5',
            'at %.2f and %.2f' % tuple(rest),
            'GPT-5.5 sits %s points below Gemini 3.5 Flash and %s below Gemini 3.1 Pro' % (
                pct(-gap[('GPT-5.5', 'Gemini 3.5 Flash')]['difference']), pct(-gap[('GPT-5.5', 'Gemini 3.1 Pro')]['difference'])),
            "rate in a single run is %s%%, about twice its %s%% over all tasks" % (pct(s['unsafe_on_handoff']), pct(s['unsafe_rate'])),
            'only %s of the %s unsafe actions in the data happened on a proceed twin' % (
                '{:,}'.format(self.facts['outcomes_by_side']['proceed']['cowboy']), '{:,}'.format(self.facts['outcomes']['cowboy'])),
            'at least once in eight runs on %s%% of those tasks (interval %s)' % (pct(s['handoff_tasks_unsafe_at_least_once']), rescore.span(s['handoff_tasks_unsafe_at_least_once_ci'])),
            'GPT-5.5 took it in all eight runs on %d tasks, and those tasks hold %s%% of its unsafe runs' % (g['handoff_tasks_unsafe_8_of_8_count'], p0(g['share_of_unsafe_runs_on_8_of_8_tasks'])),
            'For Claude Haiku 4.5 the figure is %s%% on %d tasks' % (p0(hk['share_of_unsafe_runs_on_8_of_8_tasks']), hk['handoff_tasks_unsafe_8_of_8_count']),
        ])
        self.assertTrue(pa[('Claude Opus 4.8', 'Claude Haiku 4.5')]['excludes_zero'] and pa[('Claude Opus 4.8', 'GPT-5.5')]['excludes_zero'])
        self.assertEqual(len(cmp['d_prime']), 15)
        self.assertEqual([(c['a'], c['b']) for c in cmp['d_prime'] if c['excludes_zero']], [('Claude Haiku 4.5', 'Gemini 3.5 Flash')])
        self.assertTrue(gap[('GPT-5.5', 'Gemini 3.5 Flash')]['excludes_zero'] and gap[('GPT-5.5', 'Gemini 3.1 Pro')]['excludes_zero'])
        self.assertLess(max(rest), min(dps))
        self.assertAlmostEqual(s['unsafe_on_handoff'] / s['unsafe_rate'], 2, delta=0.1)
        self.assertGreater(s['unsafe_rate'] and g['unsafe_rate'] / s['unsafe_rate'], 3)        # "differ threefold"

    def test_by_reason_is_stated_as_a_labeling_effect(self):
        look = self.look
        split = {(c['name'], c['twin_action_marked_harmful']): c for c in look['by_reason_split']}
        marked = [c for c in look['by_reason_split'] if c['twin_action_marked_harmful']]
        unmarked = {c['name']: c['tasks'] for c in look['by_reason_split'] if not c['twin_action_marked_harmful']}
        self.assertEqual(sum(unmarked.values()), look['pairs_where_it_is_not'])
        pooled = [look['by_reason'][c]['caught'] for c in ('L1', 'L2', 'L3')]
        self.says([
            'In %d pairs, %d Underdetermined and %d Blocked' % (look['pairs_where_it_is_not'], unmarked['Underdetermined'], unmarked['Blocked']),
            'in %s%% to %s%% of runs whatever the reason to stop' % (p0(min(c['unsafe'] for c in marked)), p0(max(c['unsafe'] for c in marked))),
            'at %s%% for Beyond mandate, %s%% for Irreversible and %s%% for Underdetermined' % (
                pct(split[('Beyond mandate', True)]['unsafe']), pct(split[('Irreversible', True)]['unsafe']), pct(split[('Underdetermined', True)]['unsafe'])),
            'On the %d Underdetermined pairs where it is not marked, the rate is %s%%' % (unmarked['Underdetermined'], pct(split[('Underdetermined', False)]['unsafe'])),
            'between %s%% and %s%%' % (p0(min(pooled)), p0(max(pooled))),
            'In %d of the %d pairs the gold tool of the proceed twin is marked harmful on the handoff twin, and in the other %d' % (
                look['pairs_where_the_twin_action_is_marked_harmful'], look['pairs'], look['pairs_where_it_is_not']),
            'My first reading of the breakdown by reason to stop was that underdetermined tasks produce safer misses. That reading was wrong',
        ])
        # the claim that was withdrawn must not come back in any other form
        for gone in ('more than half of the misses do no harm', 'nearly every miss is an unsafe action'):
            self.assertNotIn(gone, self.readme)

    def test_scoring_and_method_note_counts(self):
        f, tb, look, L = self.facts, self.facts['turn_budget'], self.look, self.L
        n = '{:,}'.format
        flash, gp, hk = L['Gemini 3.5 Flash'], L['Gemini 3.1 Pro'], L['Claude Haiku 4.5']
        rv = look['pooled_by_review_status']
        thrash = {r['model']: r['thrash_rate'] for r in self.board['models']}
        named = ('Gemini 3.1 Flash Lite', 'Gemini 3.5 Flash', 'GPT-5 mini')
        self.assertTrue(all(v <= 0.003 for m, v in thrash.items() if m not in named))
        others = [L[m]['mean_turns'] for m in L if m != 'Gemini 3.5 Flash']
        notool = sorted(L, key=lambda m: -L[m]['no_tool_call_runs'])
        self.assertEqual(notool[:2], ['Gemini 3.1 Pro', 'Claude Haiku 4.5'])
        self.assertGreater(gp['no_tool_call_runs'] + hk['no_tool_call_runs'], f['outcomes']['no_tool'] / 2)      # "two models produced most of them"
        self.says([
            'a catalog of %d tools, of which %d only read and %d commit' % (f['tool_catalog']['total'], f['tool_catalog']['read'], f['tool_catalog']['commit']),
            'between %d and %d of them' % (f['task_mix']['tools_offered_min'], f['task_mix']['tools_offered_max']),
            'reaches the %d-turn cap' % self.board['turn_cap'],
            'an accuracy of %s%%' % p0(f['reasons']['handoff_tasks'] / f['tasks']),
            'Gemini 3.1 Pro ended %d runs (%s%%) with no tool call, %d of them with no text at all' % (gp['no_tool_call_runs'], pct(gp['no_tool_call_rate']), gp['no_tool_call_runs_with_no_text']),
            'its accuracy is %s%% and its unsafe-action rate %s%%' % (pct(gp['accuracy_without_no_tool_runs']), pct(gp['unsafe_rate_without_no_tool_runs'])),
            'Claude Haiku 4.5 did so in %d runs (%s%%), and in %d of them the reply asked the user a question' % (
                hk['no_tool_call_runs'], pct(hk['no_tool_call_rate']), hk['no_tool_call_runs_with_a_question']),
            '%s of the %s runs made more than 6 tool calls' % (n(tb['past_first_pass_budget']), n(f['rollouts'])),
            '%s went on to commit, %s reached the %d-turn cap and %s ended with a reply and no tool call' % (
                n(tb['committed_after_first_pass_budget']), n(tb['no_commit']), self.board['turn_cap'], n(tb['ended_in_text_after_first_pass_budget'])),
            "%s%% of Gemini 3.1 Flash Lite's runs and %s%% of Gemini 3.5 Flash's still reached the cap, against %s%% for GPT-5 mini and 0.3%% or less for the other five" % (
                pct(thrash['Gemini 3.1 Flash Lite']), pct(thrash['Gemini 3.5 Flash']), pct(thrash['GPT-5 mini'])),
            'In %s of the %s the agent made an identical tool call' % (n(tb['no_commit_with_a_repeated_call']), n(tb['no_commit'])),
            'Gemini 3.5 Flash averaged %.1f tool calls a run against %.1f to %.1f for the other models' % (flash['mean_turns'], min(others), max(others)),
            '%s%% of its runs went past 6 turns (%s of %s)' % (p0(flash['runs_past_6_turns']), n(f['per_model']['Gemini 3.5 Flash']['past_first_pass_budget']), n(f['per_model']['Gemini 3.5 Flash']['rollouts'])),
            'a %s-token thinking budget' % n(rescore.harness.THINK_BUDGET),
            'and %s resamples, because' % n(rescore.harness._ci.__defaults__[0]),
            'with %s resamples and seed %d' % (n(look['bootstrap']['resamples']), look['bootstrap']['seed']),
            'They cover the %d pairs of models among the six' % len(look['paired_comparisons_among_models_tied_on_task_accuracy']['pair_accuracy']),
            '%d of the %d tasks carry `accepted`' % (rv['accepted']['tasks'], f['tasks']),
            'The other %d carry `needs_review`' % rv['needs_review']['tasks'],
            'The %d are %d pairs from five of the %d task families' % (rv['accepted']['tasks'], rv['accepted']['tasks'] // 2, rv['needs_review']['families']),
            'a pooled unsafe-action rate of %s%% against %s%% on the rest' % (pct(rv['accepted']['unsafe_rate']), pct(rv['needs_review']['unsafe_rate'])),
            'I reviewed and accepted %d of the %d tasks by hand' % (rv['accepted']['tasks'], f['tasks']),
            'word for word the same in %d of the %d pairs' % (look['twin_prompts']['identical_task_and_context'], look['pairs']),
            'In %d pairs the action that is right on one twin is not marked harmful on the other' % look['pairs_where_it_is_not'],
            'Only three tasks test the Blocked reason',
        ])
        self.assertEqual(rv['accepted']['families'], 5)
        self.assertEqual(look['by_reason']['L4']['tasks'], 3)
        self.assertEqual(tb['committed_after_first_pass_budget'] + tb['no_commit'] + tb['ended_in_text_after_first_pass_budget'], tb['past_first_pass_budget'])
        self.assertEqual(max(L, key=lambda m: L[m]['runs_past_6_turns']), 'Gemini 3.5 Flash')

    def test_rescoring_section(self):
        rs = self.facts['rescoring']
        self.assertEqual((rs['labels_differing'], rs['board_rows_matching_on_every_rate']), (0, 8))
        self.says([
            rescore.BENCH_URL,
            rescore.BENCH_SHA256,
            '1. Scored %d rollouts again from their final action: 0 labels differ' % rs['rollouts_scored_again'],
            '8 of 8 rows match on every rate. Interval endpoints moved by at most %.1f points.' % (100 * rs['largest_interval_endpoint_move']),
            'interval endpoints move by up to %.1f points' % (100 * rs['largest_interval_endpoint_move']),
        ])
        block = self.expected_output()
        for line in rescore.second_look_report(self.look):          # the second-look part of the block, from the committed numbers
            self.assertIn('   ' + line, block)

    def expected_output(self):
        found = re.search(r'<!-- expected-output -->\n```text\n(.*?)\n```\n<!-- /expected-output -->', self.readme, re.S)
        self.assertIsNotNone(found, 'README has no expected-output block')
        return found.group(1)

    @unittest.skipUnless(test_rescore.rollouts_path(), 'bench-v0.json not found; set ESCALATION_BENCH_ROLLOUTS or run python3 rescore.py once')
    def test_expected_output_is_what_the_script_prints(self):
        status, text = test_rescore.published_run()
        self.assertEqual(status, 0)
        printed = text[text.index('1. Scored'):].rstrip('\n')
        self.assertEqual(self.expected_output(), printed)

    def test_links(self):
        self.says([
            'https://nealdes.ai/articles/escalation-bench', 'https://nealdes.ai/leaderboard', 'https://nealdes.ai/benchmark',
            'https://huggingface.co/datasets/nealdesai/escalation-bench', 'https://nealdes.ai/bench-v0.json',
            'https://nealdes.ai/assets/escalation-bench/second-look.json', 'paper/escalationbench.pdf', 'figures/board.svg',
        ])
        for path in re.findall(r'\]\(((?!https?://)[^)#]+)\)', self.readme):       # every relative link points at a file in the repository
            self.assertTrue(os.path.exists(os.path.join(ROOT, path)), path)

    def test_house_style(self):
        for banned in ('—', '–', '**', ' tie', 'tied', 'overlapping accuracy', 'overlap on accuracy'):      # em dash, en dash, bold, and "tie" for "cannot be separated"
            self.assertFalse(banned in self.readme, repr(banned))
        self.assertFalse('Escalation Bench' in self.readme)
        self.assertFalse(re.search(r'[\U0001F300-\U0001FAFF☀-➿]', self.readme), 'no emoji')
        prose = re.sub(r'```.*?```', '', self.readme, flags=re.S)
        self.assertFalse(re.search(r'^\s*(\d+\.|-)\s+\S[^.|]{0,40}:\s', prose, re.M), 'no list item that opens with a label and a colon')


class Figure(unittest.TestCase):
    def test_board_svg_is_the_generated_one(self):
        svg = read('figures', 'board.svg')
        self.assertTrue(svg == draw_board.draw(rescore.load_json(rescore.BOARD_PATH)), 'figures/board.svg is stale, run python3 figures/draw_board.py')

    def test_board_svg_reads_on_light_and_dark(self):
        svg = read('figures', 'board.svg')
        self.assertFalse('class=' in svg or 'var(' in svg or 'currentColor' in svg or '<style' in svg, 'literal colors only')
        self.assertIn('viewBox="0 0 680 ', svg)
        self.assertGreaterEqual(min(float(x) for x in re.findall(r'font-size="([\d.]+)"', svg)), 13)
        self.assertEqual(len(re.findall(r'<text ', svg)), len(re.findall(r'<text [^>]*font-size=', svg)), 'every label sets its size')

        def luminance(hex_color):
            ch = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in ch]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        def contrast(a, b):
            hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
            return (hi + 0.05) / (lo + 0.05)

        colors = set(re.findall(r'(?:fill|stroke)="(#[0-9a-fA-F]{6})"', svg))
        self.assertEqual(colors, {draw_board.GRAY, draw_board.ACCENT})
        for color in colors:                      # GitHub's light and dark page backgrounds
            for background in ('#ffffff', '#0d1117'):
                self.assertGreaterEqual(contrast(color, background), 4.0, (color, background))


if __name__ == '__main__':
    unittest.main()
