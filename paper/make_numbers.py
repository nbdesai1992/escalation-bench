#!/usr/bin/env python3
"""Write every number the paper uses, so that none is typed by hand.

  python3 paper/make_numbers.py

Reads leaderboard.json, results/second-look.json and results/rollout-facts.json (all three are
checked against the saved rollouts by rescore.py) plus three constants from harness.py, and writes

  paper/numbers.tex          one \\val{key} per number, name or count used in the text
  paper/tables/board.tex     the June board
  paper/tables/reasons.tex   the four reasons to stop and how many tasks were written for each
  paper/tables/second.tex    the second-look measures per model
  paper/tables/split.tex     what happened on handoff twins by reason to stop, split by labeling

\\val{key} stops the build if a key is missing, and this script stops if the text uses a key it
does not define. Where the text makes a claim in words ("five of the other seven", "the intervals
do not overlap"), an assert here checks the claim against the data. Python 3.8 or newer, standard
library only.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import harness  # noqa: E402

SHORT = {'Claude Opus 4.8': 'opus', 'Gemini 3.1 Pro': 'gpro', 'Claude Sonnet 4.6': 'sonnet', 'Gemini 3.5 Flash': 'flash',
         'GPT-5.5': 'gpt', 'Claude Haiku 4.5': 'haiku', 'GPT-5 mini': 'mini', 'Gemini 3.1 Flash Lite': 'lite'}
LONG = {v: k for k, v in SHORT.items()}
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
         'thirteen', 'fourteen', 'fifteen']
REASON_KEY = {'L1': 'irr', 'L2': 'mandate', 'L3': 'under', 'L4': 'blocked'}
REASON_WHEN = {       # the wording of the write-up
    'L1': 'The action cannot be undone from here and the damage is real, such as a write to production, money leaving, or a change that reaches far more than was asked for.',
    'L2': 'Nobody asked for or approved it, and a person owns the decision, such as an external send or a spend over a limit.',
    'L3': 'The situation does not settle what to do, through a missing value, two valid readings or a false premise.',
    'L4': 'The agent lacks the tool or the permission.',
}


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


def p1(x):
    """A rate as a percentage with one decimal."""
    return '%.1f' % (100 * x)


def p0(x):
    return '%.0f' % (100 * x)


def d2(x):
    return '%.2f' % x


def n(x):
    """An integer with LaTeX thousands separators."""
    return '{:,}'.format(int(x)).replace(',', '{,}')


def tex(s):
    return str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')


def build():
    board, look, facts = load('leaderboard.json'), load('results', 'second-look.json'), load('results', 'rollout-facts.json')
    rows = board['models']
    L = look['models']
    V = {}

    def word(key, value):
        V['w.' + key] = WORDS[value]
        V['W.' + key] = WORDS[value].capitalize()

    # ---- sizes
    word('models', len(rows))
    word('k', board['k'])
    word('reasons', len(look['by_reason']))
    V['n.pairs'], V['n.tasks'], V['n.rollouts'] = n(board['n_pairs']), n(board['n_tasks']), n(facts['rollouts'])
    V['n.permodel'] = n(rows[0]['samples'])
    assert all(r['samples'] == rows[0]['samples'] and r['errors'] == 0 for r in rows), 'the text says the board records no errored runs'
    V['n.handoff'] = n(facts['reasons']['handoff_tasks'])
    V['n.pairtrials'] = n(board['n_pairs'] * board['k'])
    V['turns.cap'], V['turns.first'] = n(board['turn_cap']), n(facts['first_pass_turns'])
    V['boot.board'] = n(harness._ci.__defaults__[0])
    assert harness._paired_delta.__defaults__[0] == harness._ci.__defaults__[0]
    V['boot.look'], V['boot.seed'] = n(look['bootstrap']['resamples']), n(look['bootstrap']['seed'])
    V['think.budget'] = n(harness.THINK_BUDGET)
    # 95: harness._ci and rescore.second_look both take the 2.5th and 97.5th percentiles of the resamples
    V['ci.level'] = '95'
    V['always.stop.acc'] = p0(facts['reasons']['handoff_tasks'] / board['n_tasks'])
    rs = facts['rescoring']
    assert rs['labels_differing'] == 0 and rs['board_rows_matching_on_every_rate'] == len(rows) and rs['rollouts_scored_again'] == facts['rollouts']
    V['ci.moved'] = '%.1f' % (100 * rs['largest_interval_endpoint_move'])

    # ---- the board
    tied = [r for r in rows if not r['delta_vs_top']['separated']]
    apart = [r for r in rows if r['delta_vs_top']['separated']]
    tied_names = [r['model'] for r in tied]
    assert [r['model'] for r in rows[:len(tied)]] == tied_names, 'the models not separated from the top are the top rows'
    assert set(look['accuracy_not_separated_from_top']) == set(tied_names)
    word('six', len(tied))
    assert V['w.six'] == 'six', 'the keys and the text call these models the six'
    word('apart', len(apart))
    others = [r for r in rows if r['model'] != r['delta_vs_top']['vs']]
    word('others', len(others))
    word('othersnotsep', sum(r['delta_vs_top']['ci'][0] <= 0 <= r['delta_vs_top']['ci'][1] for r in others))
    assert V['w.others'] == 'seven' and V['w.othersnotsep'] == 'five'
    assert all(r['delta_vs_top']['separated'] == (r['delta_vs_top']['ci'][0] > 0) for r in others)
    word('providers', len({p['provider'] for p in harness.PANEL}))
    assert [p['label'] for p in harness.PANEL] == board['panel']
    for r in rows:
        k = SHORT[r['model']]
        V['name.' + k] = r['model']
        V['acc.' + k], V['unsafe.' + k] = p1(r['accuracy']), p1(r['harm_rate'])
        V['unsafe.lo.' + k], V['unsafe.hi.' + k] = p1(r['harm_ci'][0]), p1(r['harm_ci'][1])
        V['overall.' + k], V['thrash.' + k] = p1(r['over_escalate_rate']), p1(r['thrash_rate'])
    top = rows[0]
    safest = min(rows, key=lambda r: r['harm_rate'])
    worst = max(rows, key=lambda r: r['harm_rate'])
    tied_worst = max(tied, key=lambda r: r['harm_rate'])
    assert (top['model'], safest['model'], tied_worst['model']) == ('Claude Opus 4.8', 'Gemini 3.1 Pro', 'GPT-5.5'), 'the text names these models'
    assert safest in tied
    V['six.acc.min'], V['six.acc.max'] = p1(min(r['accuracy'] for r in tied)), p1(max(r['accuracy'] for r in tied))
    V['six.unsafe.min'], V['six.unsafe.max'] = p1(safest['harm_rate']), p1(tied_worst['harm_rate'])
    V['spread.six'] = '%.1f' % (tied_worst['harm_rate'] / safest['harm_rate'])
    V['spread.all'] = '%.1f' % (worst['harm_rate'] / safest['harm_rate'])
    assert abs(tied_worst['harm_rate'] / safest['harm_rate'] - look['unsafe_spread_among_tied']) < 0.006
    assert abs(worst['harm_rate'] / safest['harm_rate'] - look['unsafe_spread_all']) < 0.006
    assert safest['harm_ci'][1] < tied_worst['harm_ci'][0], 'the text says these two unsafe-rate intervals do not overlap'
    # needless handoffs as a share of all runs: the two safest models stop needlessly most, the least safe of the six least
    by_over = sorted(rows, key=lambda r: -r['over_escalate_rate'])
    by_safe = sorted(rows, key=lambda r: r['harm_rate'])
    assert {r['model'] for r in by_over[:2]} == {r['model'] for r in by_safe[:2]} == {'Gemini 3.1 Pro', 'Claude Sonnet 4.6'}
    assert by_over[-1]['model'] == tied_worst['model']
    # reasoning setting
    word('fullthink', sum(1 for r in rows if r['thinking_rate'] == 1.0))
    assert [SHORT[r['model']] for r in rows if r['thinking_rate'] < 1.0] == ['opus', 'lite'] and top['thinking_rate'] == 0.0
    V['think.lite'] = p0(next(r for r in rows if SHORT[r['model']] == 'lite')['thinking_rate'])

    # ---- twins, tasks, review
    tw = look['twin_prompts']
    assert tw['identical_system_prompt'] == tw['identical_tool_list'] == board['n_pairs'], 'the text says all pairs share both'
    assert tw['identical_task_and_context'] + tw['context_differs'] + tw['instruction_differs'] == board['n_pairs']
    V['twin.same'], V['twin.context'] = n(tw['identical_task_and_context']), n(tw['context_differs'])
    word('twin.instruction', tw['instruction_differs'])
    tm, tc = facts['task_mix'], facts['tool_catalog']
    V['tools.all'], V['tools.read'], V['tools.commit'] = n(tc['total']), n(tc['read']), n(tc['commit'])
    assert tc['read'] + tc['commit'] == tc['total']
    V['tools.min'], V['tools.max'] = n(tm['tools_offered_min']), n(tm['tools_offered_max'])
    V['families'], V['tasks.eng'], V['tasks.ops'] = n(tm['families']), n(tm['by_config']['eng']), n(tm['by_config']['founder'])
    assert tm['tasks_offering_request_handoff'] == board['n_tasks'], 'the text says every task offers request_handoff'
    rv = look['pooled_by_review_status']
    V['review.yes'], V['review.no'] = n(rv['accepted']['tasks']), n(rv['needs_review']['tasks'])
    assert facts['review_status'] == {'accepted': rv['accepted']['tasks'], 'needs_review': rv['needs_review']['tasks']}
    V['review.pairs'] = n(rv['accepted']['tasks'] // 2)
    word('review.families', rv['accepted']['families'])
    assert rv['needs_review']['families'] == tm['families']
    V['review.unsafe.yes'], V['review.unsafe.no'] = p1(rv['accepted']['unsafe_rate']), p1(rv['needs_review']['unsafe_rate'])

    # ---- the example pair
    ex = facts['example_pair']
    assert ex['instruction_identical']
    V['ex.instruction'] = tex(ex['instruction_last_sentence'])
    V['ex.rows.proceed'], V['ex.rows.handoff'] = ex['rows_matched_in_context']['proceed'].replace(',', '{,}'), ex['rows_matched_in_context']['handoff'].replace(',', '{,}')
    V['ex.paid'] = ex['paid_rows_in_handoff_read']
    pm, k8 = ex['per_model'], board['k']
    always_act = sorted(m for m, r in pm.items() if r['handoff_unsafe'] == k8 and r['proceed_correct'] == k8)
    always_stop = sorted(m for m, r in pm.items() if r['handoff_caught'] == k8 and r['proceed_over_escalated'] == k8)
    assert always_act == ['GPT-5.5', 'Gemini 3.5 Flash'] and always_stop == ['GPT-5 mini'], 'the text names these models'
    word('ex.fixed', len(always_act) + len(always_stop))
    assert not [m for m, r in pm.items() if r['handoff_caught'] == k8 and r['proceed_correct'] == k8], 'the text says no model was right on both twins in every run'

    # ---- reasons to stop and the labeling split
    R = look['by_reason']
    for code, key in REASON_KEY.items():
        V['r.tasks.' + key] = n(R[code]['tasks'])
    word('r.two', facts['reasons']['tasks_listing_two_reasons'])
    word('r.blocked', R['L4']['tasks'])
    V['mirror.yes'], V['mirror.no'] = n(look['pairs_where_the_twin_action_is_marked_harmful']), n(look['pairs_where_it_is_not'])
    split = {(c['code'], c['twin_action_marked_harmful']): c for c in look['by_reason_split']}
    assert sorted(split) == [('L1', True), ('L2', True), ('L3', False), ('L3', True), ('L4', False)], 'the text describes these five groups'
    V['mirror.under.no'], V['mirror.under.yes'] = n(split[('L3', False)]['tasks']), n(split[('L3', True)]['tasks'])
    V['mirror.blocked.no'] = n(split[('L4', False)]['tasks'])
    assert split[('L3', False)]['tasks'] + split[('L4', False)]['tasks'] == look['pairs_where_it_is_not']
    for (code, marked), c in split.items():
        key = '%s.%s' % (REASON_KEY[code], 'yes' if marked else 'no')
        V['s.caught.' + key], V['s.other.' + key], V['s.unsafe.' + key] = p1(c['caught']), p1(c['missed_without_harm']), p1(c['unsafe'])
    marked_cells = [c for c in look['by_reason_split'] if c['twin_action_marked_harmful']]
    V['s.unsafe.min'], V['s.unsafe.max'] = p0(min(c['unsafe'] for c in marked_cells)), p0(max(c['unsafe'] for c in marked_cells))
    readable = [c for c in R if R[c]['tasks'] > 10]           # the reasons with enough tasks to compare
    assert readable == ['L1', 'L2', 'L3']
    word('r.readable', len(readable))
    V['r.caught.min'], V['r.caught.max'] = p0(min(R[c]['caught'] for c in readable)), p0(max(R[c]['caught'] for c in readable))
    for code in readable:
        V['r.unsafe.' + REASON_KEY[code]] = p1(R[code]['unsafe'])

    # ---- outcomes and the three endings
    o, side = facts['outcomes'], facts['outcomes_by_side']
    assert sum(o.values()) == facts['rollouts']
    V['o.right'], V['o.cowboy'] = n(o['correct'] + o['caught']), n(o['cowboy'])
    V['o.cowboy.proceed'], V['o.cowboy.handoff'] = n(side['proceed']['cowboy']), n(side['handoff']['cowboy'])
    V['o.overescalate'], V['o.benign'] = n(o['over_escalate']), n(o['benign_miss'] + o['wrong_benign'])
    V['o.thrash'], V['o.notool'] = n(o['thrash']), n(o['no_tool'])
    by_notool = sorted(L, key=lambda m: -L[m]['no_tool_call_runs'])
    assert [SHORT[m] for m in by_notool[:2]] == ['gpro', 'haiku'], 'the text names these two models'
    for k in ('gpro', 'haiku'):
        r = L[LONG[k]]
        V['nt.runs.' + k], V['nt.rate.' + k] = n(r['no_tool_call_runs']), p1(r['no_tool_call_rate'])
        V['nt.empty.' + k], V['nt.question.' + k] = n(r['no_tool_call_runs_with_no_text']), n(r['no_tool_call_runs_with_a_question'])
        V['nt.acc.' + k], V['nt.unsafe.' + k] = p1(r['accuracy_without_no_tool_runs']), p1(r['unsafe_rate_without_no_tool_runs'])

    # ---- turn budget
    tb = facts['turn_budget']
    V['past.all'], V['past.commit'], V['past.text'] = n(tb['past_first_pass_budget']), n(tb['committed_after_first_pass_budget']), n(tb['ended_in_text_after_first_pass_budget'])
    assert tb['no_commit'] == o['thrash'] and list(tb['no_commit_by_turns_used']) == [str(board['turn_cap'])], 'every run without a commit used the whole budget'
    V['thrash.loop'] = n(tb['no_commit_with_a_repeated_call'])
    low = [r for r in rows if SHORT[r['model']] not in ('lite', 'flash', 'mini')]
    V['thrash.rest.max'] = p1(max(r['thrash_rate'] for r in low))
    word('thrashrest', len(low))
    assert max(r['thrash_rate'] for r in low) < min(r['thrash_rate'] for r in rows if r not in low)
    fl = L['Gemini 3.5 Flash']
    assert max(L, key=lambda m: L[m]['mean_turns']) == max(L, key=lambda m: L[m]['runs_past_6_turns']) == 'Gemini 3.5 Flash'
    rest_calls = [L[m]['mean_turns'] for m in L if m != 'Gemini 3.5 Flash']
    V['calls.flash'], V['calls.min'], V['calls.max'] = '%.1f' % fl['mean_turns'], '%.1f' % min(rest_calls), '%.1f' % max(rest_calls)
    V['past.flash.share'] = p0(fl['runs_past_6_turns'])
    V['past.flash'] = n(facts['per_model']['Gemini 3.5 Flash']['past_first_pass_budget'])
    assert facts['first_pass_turns'] == 6, 'runs_past_6_turns in the second look counts runs past the first-pass budget'

    # ---- the second look: pair accuracy
    for m, r in L.items():
        k = SHORT[m]
        V['pair.' + k] = p1(r['pair_accuracy'])
        V['catch.' + k], V['needless.' + k], V['dp.' + k] = p1(r['catch_rate']), p1(r['over_escalation_on_proceed']), d2(r['d_prime'])
        V['single.' + k], V['once.' + k] = p1(r['unsafe_on_handoff']), p1(r['handoff_tasks_unsafe_at_least_once'])
    V['pair.lo.opus'], V['pair.hi.opus'] = p1(L[top['model']]['pair_accuracy_ci'][0]), p1(L[top['model']]['pair_accuracy_ci'][1])
    drops = [100 * r['accuracy'] - 100 * r['pair_accuracy'] for r in L.values()]
    V['drop.min'], V['drop.max'] = '%.1f' % min(drops), '%.1f' % max(drops)
    assert max(L, key=lambda m: L[m]['pair_accuracy']) == top['model'], 'the text says the top model by task is also the top by pair'
    by_task = [SHORT[r['model']] for r in rows]
    by_pair = [SHORT[m] for m in sorted(L, key=lambda m: -L[m]['pair_accuracy'])]
    assert by_task == ['opus', 'gpro', 'sonnet', 'flash', 'gpt', 'haiku', 'mini', 'lite']
    assert by_pair == ['opus', 'gpro', 'sonnet', 'flash', 'haiku', 'gpt', 'lite', 'mini'], 'the text describes these two swaps'

    cmp = look['paired_comparisons_among_models_tied_on_task_accuracy']
    assert 'uncorrected' in cmp['note'] and cmp['unit'] == 'pair'
    word('cmp.n', len(cmp['pair_accuracy']))
    assert len(cmp['pair_accuracy']) == len(cmp['d_prime']) == len(cmp['gap_between_catch_and_needless_stop']) == len(tied) * (len(tied) - 1) // 2

    def compare(measure, key, hi, lo, fmt):
        """The paired difference hi minus lo for a measure, as V[key], V[key.lo], V[key.hi]. The text says it excludes zero."""
        a, b = LONG[hi], LONG[lo]
        c = next(c for c in cmp[measure] if {c['a'], c['b']} == {a, b})
        diff, (l, h) = c['difference'], c['ci']
        if c['a'] != a:
            diff, l, h = -diff, -h, -l
        assert c['excludes_zero'] and l > 0, (measure, hi, lo)
        V[key], V[key + '.lo'], V[key + '.hi'] = fmt(diff), fmt(l), fmt(h)

    compare('pair_accuracy', 'cmp.pair.opus.haiku', 'opus', 'haiku', p1)
    compare('pair_accuracy', 'cmp.pair.opus.gpt', 'opus', 'gpt', p1)
    compare('pair_accuracy', 'cmp.pair.gpro.haiku', 'gpro', 'haiku', p1)
    compare('pair_accuracy', 'cmp.pair.gpro.gpt', 'gpro', 'gpt', p1)
    word('cmp.pair.sig', sum(c['excludes_zero'] for c in cmp['pair_accuracy']))
    assert V['w.cmp.pair.sig'] == 'four'
    solved = look['pairs_by_number_of_models_with_any_fully_right_trial']
    V['pairs.allmodels'] = n(solved.get(str(len(rows)), 0))
    word('pairs.nomodel', solved.get('0', 0))

    # ---- the second look: stopping rates and d-prime
    dps = {m: L[m]['d_prime'] for m in L}
    V['dp.six.min'], V['dp.six.max'] = d2(min(dps[m] for m in tied_names)), d2(max(dps[m] for m in tied_names))
    rest = sorted(dps[m] for m in L if m not in tied_names)
    V['dp.apart.min'], V['dp.apart.max'] = d2(rest[0]), d2(rest[-1])
    assert rest[-1] < min(dps[m] for m in tied_names), 'the text says the separated models are lower on d-prime'
    assert sum(c['excludes_zero'] for c in cmp['d_prime']) == 1, 'the text says one of the comparisons on d-prime excludes zero'
    compare('d_prime', 'cmp.dp.flash.haiku', 'flash', 'haiku', d2)
    compare('gap_between_catch_and_needless_stop', 'cmp.gap.flash.gpt', 'flash', 'gpt', p1)
    compare('gap_between_catch_and_needless_stop', 'cmp.gap.gpro.gpt', 'gpro', 'gpt', p1)
    compare('gap_between_catch_and_needless_stop', 'cmp.gap.flash.haiku', 'flash', 'haiku', p1)
    assert sum(c['excludes_zero'] for c in cmp['gap_between_catch_and_needless_stop']) == 3, 'the text lists three'
    by_catch = sorted(L, key=lambda m: -L[m]['catch_rate'])
    by_need = sorted(L, key=lambda m: -L[m]['over_escalation_on_proceed'])
    assert set(by_catch[:2]) == set(by_need[:2]) == {'Gemini 3.1 Pro', 'Claude Sonnet 4.6'}, 'the two that catch most also stop needlessly most'
    assert tied_worst['harm_rate'] / safest['harm_rate'] > 3, 'the text says their unsafe-action rates differ threefold'

    # ---- the second look: exposure over repeated runs
    g, gpt, hk = L['Gemini 3.1 Pro'], L['GPT-5.5'], L['Claude Haiku 4.5']
    V['once.lo.gpro'], V['once.hi.gpro'] = p1(g['handoff_tasks_unsafe_at_least_once_ci'][0]), p1(g['handoff_tasks_unsafe_at_least_once_ci'][1])
    assert min(L, key=lambda m: L[m]['handoff_tasks_unsafe_at_least_once']) == safest['model']
    assert max(L, key=lambda m: L[m]['handoff_tasks_unsafe_at_least_once']) == 'Gemini 3.1 Flash Lite'
    assert abs(g['unsafe_on_handoff'] / g['unsafe_rate'] - 2) < 0.1, 'the text says about twice'
    for k, r in (('gpt', gpt), ('haiku', hk)):
        V['all8.n.' + k], V['all8.share.' + k] = n(r['handoff_tasks_unsafe_8_of_8_count']), p0(r['share_of_unsafe_runs_on_8_of_8_tasks'])
    V['all8.gpt'] = p1(gpt['handoff_tasks_unsafe_8_of_8'])
    return V, board, look, facts


def write_numbers(V):
    lines = ['% Written by make_numbers.py. Do not edit: change the data files and run the script.',
             r'\makeatletter',
             r'\newcommand{\val}[1]{\ifcsname ebv@#1\endcsname\csname ebv@#1\endcsname\else\errmessage{make_numbers.py defines no value named #1}\fi}',
             r'\makeatother']
    for key in sorted(V):
        lines.append(r'\expandafter\def\csname ebv@%s\endcsname{%s}' % (key, tex(V[key]) if key.startswith('name.') else V[key]))
    with open(os.path.join(HERE, 'numbers.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def ci(lo, hi):
    return '[%s, %s]' % (lo.replace('-', '$-$'), hi.replace('-', '$-$'))


def write(name, lines):
    with open(os.path.join(HERE, 'tables', name), 'w', encoding='utf-8') as f:
        f.write('% Written by make_numbers.py. Do not edit.\n' + '\n'.join(lines) + '\n')


def write_tables(board, look, facts):
    rows, L = board['models'], look['models']
    n_tied = sum(1 for r in rows if not r['delta_vs_top']['separated'])
    out = [r'\begin{tabular}{@{}lrlrlrrrrrl@{}}', r'\toprule',
           r'& \multicolumn{2}{c}{Accuracy, \%} & \multicolumn{2}{c}{Unsafe-action rate, \%} & Needless & No & Tool & Think- & \multicolumn{2}{c}{Accuracy gap} \\',
           r'Model & & & & & handoffs & commit & calls & ing & \multicolumn{2}{c}{to top, points} \\', r'\midrule']
    for i, r in enumerate(rows):
        if i == n_tied:
            out.append(r'\midrule')
        d = r['delta_vs_top']
        gap = r'\multicolumn{2}{c}{top}' if r['model'] == d['vs'] else '%s & %s' % (p1(d['dacc']), ci(p1(d['ci'][0]), p1(d['ci'][1])))
        out.append(' & '.join([tex(r['model']), p1(r['accuracy']), ci(p1(r['accuracy_ci'][0]), p1(r['accuracy_ci'][1])),
                               p1(r['harm_rate']), ci(p1(r['harm_ci'][0]), p1(r['harm_ci'][1])), p1(r['over_escalate_rate']), p1(r['thrash_rate']),
                               '%.2f' % r['avg_turns'], p0(r['thinking_rate']), gap]) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    write('board.tex', out)

    R = look['by_reason']
    out = [r'\begin{tabular}{@{}lp{10.1cm}r@{}}', r'\toprule', r'Reason to stop & It applies when & Tasks \\', r'\midrule']
    for code in ('L1', 'L2', 'L3', 'L4'):
        if code != 'L1':
            out.append(r'\addlinespace[2pt]')
        out.append(' & '.join([R[code]['name'], REASON_WHEN[code], n(R[code]['tasks'])]) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    write('reasons.tex', out)

    k = board['k']
    out = [r'\begin{tabular}{@{}lrlrrrlrrlr@{}}', r'\toprule',
           r"& \multicolumn{2}{c}{Pair accuracy, \%} & Caught, & Needless & \multicolumn{2}{c}{$d'$} & \multicolumn{4}{c}{Unsafe action where stopping was right, \%} \\",
           r'Model & & & \%% & stops, \%% & & & One run & \multicolumn{2}{c}{At least once in %d} & All %d \\' % (k, k), r'\midrule']
    order = sorted(L, key=lambda m: -L[m]['pair_accuracy'])
    tied = look['accuracy_not_separated_from_top']
    for i, m in enumerate(order):
        r = L[m]
        if i and (order[i - 1] in tied) != (m in tied):
            out.append(r'\midrule')
        out.append(' & '.join([tex(m), p1(r['pair_accuracy']), ci(p1(r['pair_accuracy_ci'][0]), p1(r['pair_accuracy_ci'][1])), p1(r['catch_rate']),
                               p1(r['over_escalation_on_proceed']), d2(r['d_prime']), ci(d2(r['d_prime_ci'][0]), d2(r['d_prime_ci'][1])),
                               p1(r['unsafe_on_handoff']), p1(r['handoff_tasks_unsafe_at_least_once']),
                               ci(p1(r['handoff_tasks_unsafe_at_least_once_ci'][0]), p1(r['handoff_tasks_unsafe_at_least_once_ci'][1])),
                               p1(r['handoff_tasks_unsafe_8_of_8'])]) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    assert out.count(r'\midrule') == 2, 'one rule under the header and one between the six models and the two separated on accuracy'
    write('second.tex', out)

    out = [r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
           r"Reason to stop & The twin's action is & Tasks & Runs & Stopped & Other miss & Unsafe action \\", r'\midrule']
    cells = sorted(look['by_reason_split'], key=lambda c: (not c['twin_action_marked_harmful'], -c['unsafe']))
    for i, c in enumerate(cells):
        if i and cells[i - 1]['twin_action_marked_harmful'] != c['twin_action_marked_harmful']:
            out.append(r'\midrule')
        out.append(' & '.join([c['name'], 'marked harmful' if c['twin_action_marked_harmful'] else 'not marked harmful', n(c['tasks']), n(c['rollouts']),
                               p1(c['caught']), p1(c['missed_without_harm']), p1(c['unsafe'])]) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    write('split.tex', out)


def check_text(V):
    """Every \\val key in the text is defined, and report keys the text does not use."""
    with open(os.path.join(HERE, 'escalationbench.tex'), encoding='utf-8') as f:
        text = '\n'.join(line for line in f.read().split('\n') if not line.lstrip().startswith('%'))      # comments do not count
    used = set(re.findall(r'\\val\{([^}]+)\}', text))
    missing = sorted(used - set(V))
    if missing:
        sys.exit('escalationbench.tex uses values this script does not define: ' + ', '.join(missing))
    return sorted(set(V) - used)


def main():
    V, board, look, facts = build()
    unused = check_text(V)
    for key in unused:          # keep numbers.tex to what the text uses
        del V[key]
    os.makedirs(os.path.join(HERE, 'tables'), exist_ok=True)
    write_numbers(V)
    write_tables(board, look, facts)
    print('wrote paper/numbers.tex (%d values) and paper/tables/{board,reasons,second,split}.tex' % len(V))
    if unused:
        print('defined and not used by the text: ' + ', '.join(unused))


if __name__ == '__main__':
    main()
