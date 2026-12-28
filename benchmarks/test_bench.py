import contextlib
import datetime as dt
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import agent_tokens, aws, bench, calibration, fusion, multi_image, quality


class AgentTokenTests(unittest.TestCase):
    def test_reviewed_tasks(self):
        labels = {q['category']: set(q['relevant'])
                  for q in bench.read(bench.HERE / 'corpora/quality-500.json')['queries']
                  if q['kind'] == 'category'}
        categories = {'buses': 'bus', 'cats': 'cat', 'hydrant': 'fire hydrant',
                      'elephant': 'elephant', 'zebras': 'zebra', 'pizza': 'pizza',
                      'tennis': 'tennis racket', 'skiing': 'skis'}
        for name, category in categories.items():
            task = agent_tokens.TASKS[name]
            self.assertTrue(1 <= len(task.answers) <= 4)
            self.assertTrue(task.answers <= {'photos/' + path for path in labels[category]})
            self.assertTrue(task.prompt.endswith('{"paths": []}).'))
        self.assertEqual(agent_tokens.TASKS['penguins'].answers, set())
        self.assertTrue(agent_tokens.NOTES['C'].startswith(agent_tokens.NOTES['B']))
        self.assertNotIn('contact-sheet', agent_tokens.NOTES['B'])

    def test_subset_includes_all_answers(self):
        rows = bench.inputs()
        small = agent_tokens.subset(rows, 100)
        self.assertEqual(small, agent_tokens.subset(rows, 100))
        files = {'photos/' + row['file_name'] for row in small}
        self.assertEqual(len(files), 100)
        for task in agent_tokens.TASKS.values():
            self.assertTrue(task.answers <= files)
        self.assertEqual(agent_tokens.subset(rows, 500), rows)

    def test_plans(self):
        for count, reps, expected in [(2, 1, [2, 18, 18]), (3, 2, [3, 36, 36]), (9, 3, [9, 54, 54])]:
            tasks = 'buses pizza tennis skiing cats hydrant elephant zebras penguins'.split()
            argv = ['bench.py', 'agent-tokens', '--dry-run', '--tasks', *tasks, '--sizes', '100', '500',
                    '--a-tasks', *tasks[:count], '--a-repetitions', '1', '--repetitions', str(reps)]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(bench.main(), 0)
            plan = out.getvalue()
            self.assertEqual([plan.count(f'-{c}-') for c in 'ABC'], expected)
            self.assertNotIn('-500-A-', plan)
            if reps == 1:
                self.assertEqual([s for s in plan.splitlines() if '-A-' in s],
                                 ['buses-100-A-1', 'pizza-100-A-1'])

    def test_codex_stream(self):
        # Trimmed from the scripted pizza check. The hand-run pilot had no exec stream.
        lines = r'''{"type":"thread.started","thread_id":"trial"}
{"type":"item.completed","item":{"type":"command_execution","command":"/bin/zsh -c 'visiongrep pizza photos --json --top 36 --contact-sheet sheet.png'"}}
{"type":"item.started","item":{"type":"tool_call","tool":"view_image"}}
{"type":"item.completed","item":{"type":"tool_call","tool":"view_image"}}
{"type":"item.completed","item":{"type":"tool_call","tool":"view_image"}}
{"type":"item.completed","item":{"type":"agent_message","text":"{\"paths\":[\"photos/000000173004.jpg\"]}","phase":"final_answer"}}
{"type":"turn.completed","usage":{"input_tokens":47457,"cached_input_tokens":43800,"cache_write_input_tokens":0,"output_tokens":224,"reasoning_output_tokens":0}}'''.splitlines()
        messages = [{'input_tokens': i, 'total_tokens': n} for i, n in
                    [(11492, 11610), (11691, 11735), (11922, 11968), (12352, 12368)]]
        answers = agent_tokens.TASKS['pizza'].answers
        last = '{"paths":["photos/000000173004.jpg"]}\n'
        with patch.object(agent_tokens, 'codex_usage', return_value=('gpt-6-luna', messages)):
            record = agent_tokens.parse_codex(lines, answers, Path('/work'), last)
            missing = agent_tokens.parse_codex(lines[:-1], answers, Path('/work'), last)
            mismatch = agent_tokens.parse_codex(lines, answers, Path('/work'), '{"paths":[]}')
            lines[-2] = json.dumps({'type': 'item.completed', 'item': {
                'type': 'agent_message', 'text': 'Unable to verify.'}})
            invalid = agent_tokens.parse_codex(lines, answers, Path('/work'), 'Unable to verify.')
        self.assertEqual(invalid['outcome'], 'invalid answer')
        self.assertNotIn('precision', invalid)
        self.assertEqual(missing['outcome'], 'error')
        self.assertEqual(mismatch['outcome'], 'error')
        self.assertEqual(record['outcome'], 'completed')
        self.assertEqual((record['reads'], record['calls'], record['turns']), (2, 1, 4))
        self.assertEqual((record['input_tokens'], record['cache_read_input_tokens']), (3657, 43800))
        self.assertEqual((record['total'], record['above'], record['first_input']), (47681, 1713, 11492))

    def test_pilot_overhead(self):
        # Contact-sheet desktop pilot, including cached input in each call.
        record = dict(total=89158, turn_tokens=[21525, 21759, 22392, 23482])
        agent_tokens.overhead(record, 21384)
        self.assertEqual(record['above'], 3622)

    def test_codex_session_counters(self):
        usage = {'input_tokens': 21384, 'cached_input_tokens': 21123, 'output_tokens': 141,
                 'total_tokens': 21525}
        events = [
            {'type': 'turn_context', 'payload': {'model': 'gpt-6-luna'}},
            {'type': 'event_msg', 'payload': {'type': 'token_count', 'info': None}},
            {'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {'last_token_usage': usage}}},
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, 'home', return_value=Path(tmp)):
            folder = Path(tmp) / '.codex/sessions/2026/12/27'
            folder.mkdir(parents=True)
            (folder / 'rollout-test-id.jsonl').write_text('\n'.join(map(json.dumps, events)))
            self.assertEqual(agent_tokens.codex_usage('id'), ('gpt-6-luna', [usage]))
            self.assertEqual(agent_tokens.codex_usage('other'), (None, []))

    def test_agent_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Path(tmp) / 'host'
            host.mkdir()
            for tool in ('visiongrep', 'python3', 'magick', 'cargo'):
                (host / tool).touch(mode=0o755)
            for condition in 'ABC':
                root = Path(tmp) / condition
                root.mkdir()
                binary = root / 'visiongrep'
                if condition != 'A':
                    binary.touch(mode=0o755)
                with patch.dict(os.environ, PATH=os.pathsep.join([str(host)] * 2)):
                    env = agent_tokens.environment(root, condition)
                found = shutil.which('visiongrep', path=env['PATH'])
                self.assertEqual(found, None if condition == 'A' else str(binary))
                for tool in ('python3', 'magick', 'cargo'):
                    path = shutil.which(tool, path=env['PATH'])
                    self.assertTrue(Path(path).samefile(host / tool))

    def test_album_answers(self):
        for task in agent_tokens.ALBUMS.values():
            self.assertTrue(12 <= len(task.answers) <= 25)
            self.assertEqual(len(task.answers), len(task.ids))

    def test_timeout(self):
        command = [sys.executable, '-c', 'import time; time.sleep(60)']
        outcome, code = agent_tokens.execute(command, Path.cwd(), {}, '', .05, None, None)
        self.assertEqual(outcome, 'timeout')
        self.assertNotEqual(code, 0)

    def test_score(self):
        cwd = Path('/work')
        answer = 'Done.\n{"paths":["./photos/a.jpg","/work/photos/a.jpg","other/b.jpg"]}'
        self.assertEqual(agent_tokens.score(answer, {'photos/a.jpg', 'photos/b.jpg'}, cwd),
                         {'precision': .5, 'recall': .5})
        self.assertEqual(agent_tokens.score(answer, set(), cwd), {'none': 0})
        self.assertEqual(agent_tokens.score('{"paths":[]}', set(), cwd), {'none': 1})
        for invalid in ('', 'none', '{"paths":null}', '{"paths":[123]}', '{"paths":[]}\nextra'):
            self.assertIsNone(agent_tokens.score(invalid, set(), cwd))

    def test_stream(self):
        def tool(name, **params):
            return {'type': 'tool_use', 'name': name, 'input': params}
        usage = dict(zip(agent_tokens.TOKENS, [100, 20, 30, 400]))
        msg = {'id': 'one', 'model': 'served', 'usage': usage}
        events = [
            {'type': 'system'},
            {'type': 'assistant', 'message': dict(msg, content=[tool('Read', file_path='sheet.PNG')])},
            {'type': 'assistant', 'message': dict(msg, content=[
                tool('Read', file_path='a.jpg'), tool('Read', file_path='notes.txt'),
                tool('Bash', command='visiongrep dog photos; visiongrep cat photos')])},
            {'type': 'result', 'subtype': 'success', 'result': '{"paths":[]}', 'usage': usage,
             'total_cost_usd': .03, 'num_turns': 1, 'duration_ms': 950},
        ]
        record = agent_tokens.parse(map(json.dumps, events), set(), Path('/work'))
        self.assertEqual(record['result'], events[-1])
        self.assertEqual(record['model'], 'served')
        self.assertEqual(record['turn_tokens'], [550])
        self.assertEqual(record['total'], 550)
        self.assertEqual(record['outcome'], 'completed')
        self.assertEqual((record['reads'], record['calls'], record['tools']), (2, 2, 4))
        self.assertEqual((record['usd'], record['turns'], record['duration_ms']), (.03, 1, 950))
        for subtype, outcome in [('error_max_turns', 'turn cap'), ('error_max_budget_usd', 'budget cap'),
                                 ('error_during_execution', 'error')]:
            events[-1]['subtype'] = subtype
            record = agent_tokens.parse(map(json.dumps, events), set(), Path('/work'))
            self.assertEqual(record['outcome'], outcome)
            self.assertNotIn('none', record)

    def test_report_compares_only_shared_tasks(self):
        records = {}
        for task, condition, rep, total in [('buses', 'A', 1, 60), ('buses', 'C', 1, 10),
                                            ('buses', 'C', 2, 30), ('cats', 'C', 1, 900)]:
            records[agent_tokens.Trial(task, 100, condition, rep)] = dict(
                task=task, total=total, outcome='completed', model='served', turn_tokens=[total],
                precision=1, recall=.5)
        report = agent_tokens.summary(records, 'test')
        self.assertIn('20 [10–30]', report)
        self.assertIn('All | A/C | 1 | 3.00× | 100.0%/50.0%/— (1/1) | 100.0%/50.0%/— (2/2)', report)


class MultiImageTests(unittest.TestCase):
    def test_scores(self):
        raw, best = multi_image.aggregate([[0.25, 0.75], [0.5, 0.25]])
        self.assertEqual(raw, [0.375, 0.5])
        self.assertEqual(best, [0.5, 0.75])
        scores = multi_image.normalized({'a': {'b': 0.5}}, ['a', 'b'], raw)
        self.assertAlmostEqual(scores[1], 0.5 / (math.sqrt(3) / 2))

    def test_same_draws_are_deterministic_and_exclude_references(self):
        members = {1: set('abcdef'), 2: set('abcde')}
        draws = list(multi_image.tasks('same', members, {}, 3))
        self.assertEqual(draws, list(multi_image.tasks('same', members, {}, 3)))
        self.assertEqual(len(draws), 10)
        self.assertNotEqual(draws[0].refs, draws[1].refs)
        for task in draws:
            self.assertEqual(task.relevant, members[1].difference(task.refs))

    def test_same_excludes_all_references_even_for_single(self):
        task = multi_image.Task('same', ['a', 'b'], {'c'}, {1})
        matrix = {'a': dict(b=1, c=0.8, d=0.5), 'b': dict(a=1, c=0.6, d=0.7), 'c': {}, 'd': {}}
        categories = {'a': {1}, 'b': {1}, 'c': {1}, 'd': {2}}
        results = multi_image.evaluate('same', task, matrix, categories, {})
        self.assertEqual(results['single'], (1, 0.1, 1.5))

    def test_max_accepts_if_any_reference_passes(self):
        task = multi_image.Task('same', ['a', 'b'], set(), {1})
        matrix = {'a': dict(b=0.5, c=0.2, d=0.5), 'b': dict(a=0.5, c=0.6, d=0.4), 'c': {}, 'd': {}}
        categories = {'a': {1}, 'b': {1}, 'c': {2}, 'd': {2}}
        thresholds = {}
        multi_image.evaluate('same', task, matrix, categories, thresholds)
        self.assertEqual(thresholds[2, 'max'][1], [True, False])
        self.assertEqual(thresholds[2, 'single'][1].count(True), 1)

    def test_mixed_rejects_shared_third_category(self):
        members = {1: set('abcd'), 2: set('efgh')}
        categories = {'a': {1, 3}, 'e': {2, 3}}
        self.assertEqual(list(multi_image.tasks('mixed', members, categories, 1)), [])
        categories['e'] = {2}
        task, = multi_image.tasks('mixed', members, categories, 1)
        self.assertEqual(task.relevant, set('bcdfgh'))

    def test_unlike_requires_one_third_overlap_after_removing_likes(self):
        members = {1: set('bcdefghi'), 2: set('ade')}
        task, = multi_image.tasks('unlike', members, {}, 2)
        self.assertEqual(task.refs, ['b', 'c', 'a'])
        self.assertEqual(task.relevant, set('fghi'))
        members[2].remove('e')
        self.assertEqual(list(multi_image.tasks('unlike', members, {}, 2)), [])


class FusionTests(unittest.TestCase):
    def test_scores(self):
        pair = fusion.terms('abcd', [1, None, 3, 5], [4, 100, 3, 2], {'b', 'd'})
        self.assertEqual(pair.relevant, {2})
        z = 1 / 1.4826
        self.assertEqual(pair.za, [-z, 0, z])
        self.assertEqual(pair.zb, [z, 0, -z])
        self.assertEqual(fusion.combine(pair, 'raw-sum', 1), [5, 6, 7])
        self.assertEqual(fusion.combine(pair, 'raw-sum', -0.5), [-1, 1.5, 4])
        self.assertEqual(fusion.combine(pair, 'z-sum', 1), [0, 0, 0])
        self.assertEqual(fusion.combine(pair, 'z-sum', -1), [-2 * z, 0, 2 * z])

    def test_metrics(self):
        scores = [1] * 10 + [2]
        self.assertEqual(fusion.metrics(scores, {0, 8, 9}), (1, 0.2, 2))
        self.assertEqual(fusion.metrics(scores, {9}), (0, 0, 10))

    def test_tasks(self):
        members = {1: set('abcdefgh'), 2: set('abcdijk')}
        expected = {'and': 'abcd', 'not': 'efgh', 'image+text': 'bcd', 'image-not': 'efgh'}
        for kind, matches in expected.items():
            count, train, test = fusion.tasks(kind, members, {1: 'a'})
            self.assertEqual(count, 2 if kind == 'not' else 1)
            task = next(t for t in train + test if t.a == 1)
            self.assertEqual(task.relevant, set(matches))
            for missing in ('abd', 'ef', 'i'):
                few = {a: names - set(missing) for a, names in members.items()}
                self.assertEqual(fusion.tasks(kind, few, {1: 'c'})[0], 0)
        members[1].remove('d')
        self.assertEqual(fusion.tasks('image+text', members, {1: 'a'})[0], 0)
        self.assertEqual(fusion.tasks('image-not', members, {1: 'e'})[2][0].relevant, set('fgh'))

    def test_oracle_excludes_baselines(self):
        a, b = [0] * 10 + [1], [2] * 10 + [0]
        pair = fusion.Terms(a, b, a, b, {10})
        results = fusion.evaluate(pair, {}, None)
        self.assertEqual(results['A only'], (1, 0.1, 1))
        self.assertEqual(results['oracle'], (0, 0, 10))
        self.assertEqual(fusion.evaluate(pair, {}, a)['oracle'], (1, 0.1, 1))

    def test_and_pairs_and_split(self):
        members = {a: {0, 1, 2, 3 * a, 3 * a + 1, 3 * a + 2} for a in range(12, 0, -1)}
        count, train, test = fusion.tasks('and', members, {})
        self.assertEqual((count, len(train), len(test)), (66, 46, 20))
        expected = {f'and:{a}:{b}' for a in members for b in members if a < b}
        self.assertEqual({t.intent for t in train + test}, expected)
        training = calibration.training_intents(dict(intent=key) for key in expected)
        self.assertEqual({t.intent for t in train}, training)

    def test_ordered_pairs(self):
        members = {1: set('abcdefgh'), 2: set('abcdijkl')}
        for kind in ('not', 'image+text', 'image-not'):
            _, train, test = fusion.tasks(kind, members, {1: 'e', 2: 'i'})
            self.assertEqual({(t.a, t.b) for t in train + test}, {(1, 2), (2, 1)})

    def test_negation_third(self):
        members = {1: set('abcdef'), 2: set('abijk')}
        def eligible(kind, references):
            _, train, test = fusion.tasks(kind, members, references)
            return any(t.a == 1 for t in train + test)

        self.assertTrue(eligible('not', {}))  # 2/6
        members[1].add('g')
        self.assertFalse(eligible('not', {}))  # 2/7
        self.assertTrue(eligible('image-not', {1: 'g'}))  # 2/6
        self.assertFalse(eligible('image-not', {1: 'a'}))  # 1/6

    def test_paired_counts(self):
        hits = [(1, 0), (0, 1), (1, 0), (1, 1), (0, 0), (1, 1)]
        for method in ('z-sum', 'phrase'):
            rows = [{method: (hit, 0, 0), 'raw-sum': (raw, 0, 0)} for hit, raw in hits]
            self.assertEqual(fusion.paired_counts(rows, method), (2, 1, 3))

    def test_tune(self):
        for gap, expected in [(0.1, 0.25), (0.4, 0.5), (0.8, 1)]:
            a, b = [gap] * 10 + [0], [1] * 10 + [0]
            pair = fusion.Terms(a, b, a, b, {10})
            for method in fusion.SUMS:
                self.assertEqual(fusion.tune([pair], method), expected)


class CalibrationTests(unittest.TestCase):
    def test_robust_cutoff(self):
        folder = calibration.summarize([0.1, 0.2, 0.5, 0.8], range(4), set())
        self.assertAlmostEqual(calibration.robust_z(folder, 2), 0.35 + 2 * 1.4826 * 0.2)
        flat = calibration.summarize([0.1, 0.1, 0.8], range(3), set())
        self.assertEqual(calibration.robust_z(flat, 0), math.inf)

    def test_top_ten(self):
        scores = [i / 10 for i in range(11)]
        folder = calibration.summarize(scores, range(11), {8})
        self.assertEqual(folder.position, 2)
        self.assertEqual(calibration.metrics(folder, 0.6), (5, True, 3))
        self.assertEqual(calibration.metrics(folder, 0.9), (2, False, 2))
        self.assertEqual(calibration.metrics(folder, 1.1), (0, False, 0))
        absent = calibration.summarize(scores, range(11), set())
        self.assertIsNone(absent.position)
        self.assertEqual(calibration.metrics(absent, 0), (10, False, 10))

    def test_sampling(self):
        args = ([0, 1], list(range(2, 20)), 10, 1, 3)
        columns = calibration.sample(*args)
        self.assertEqual(columns, calibration.sample(*args))
        self.assertEqual(len(set(columns)), 10)
        self.assertEqual(len(set(columns) & {0, 1}), 1)

    def test_intent_split(self):
        queries = [dict(intent=intent, kind='category', modality='text', relevant=['a'],
                        scores=[0.8] + [0.1] * 10) for intent in ('cat', 'cat', 'dog')]
        train, test, _, _ = calibration.simulate(dict(images=list('abcdefghijk'), queries=queries), {})
        left, right = train['text']['needle-10'], test['text']['needle-10']
        self.assertTrue(left.keys().isdisjoint(right))
        self.assertEqual(len((left | right)['cat']), 10)

    def test_unrelated_images(self):
        categories = {'a': {1}, 'ref': {1, 2}, 'b': {2, 3}, 'c': {3}}
        query = dict(modality='image', scores=[0.8, None, 0.5, 0.2])
        columns = calibration.unrelated_columns(list(categories), query, {0}, categories)
        self.assertEqual(columns, [3])

    def test_too_few_relevant_images(self):
        query = dict(intent='cat', kind='category', modality='text',
                     relevant=list(range(24)), scores=[0.1] * 60)
        matrix = dict(images=list(range(60)), queries=[query])
        _, _, skipped, _ = calibration.simulate(matrix, {})
        self.assertEqual(skipped['dense-50'], 1)
        self.assertEqual(skipped['dominant-50'], 1)

    def test_intent_and_scenario_weights(self):
        hit = calibration.summarize([0.8], [0], {0})
        miss = calibration.summarize([0.1], [0], {0})
        split = {'needle-10': {'cat': [hit, hit, hit, miss], 'dog': [miss]},
                 'needle-50': {'cat': [hit]}, 'absent-10': {'dog': [miss]}}
        false, hits, inspections = calibration.evaluate(calibration.weighted(split), calibration.fixed)
        self.assertEqual(false, 0)
        self.assertAlmostEqual(hits, (0.75 / 2 + 1) / 2)
        self.assertAlmostEqual(inspections, (0.75 / 2 + 1) / 3)

    def test_selection(self):
        candidates = [(0.1, (0.11, 1.0, 1)), (0.2, (0.08, 0.9, 3)),
                      (0.4, (0.09, 0.9, 2)), (0.3, (0.10000000001, 0.9, 2)),
                      (0.5, (0.06, 0.8, 1))]
        self.assertEqual(calibration.select(candidates, 0.10), 0.3)
        self.assertIsNone(calibration.select(candidates, 0.05))


class ComparisonTests(unittest.TestCase):
    def test_change_and_paired_bootstrap(self):
        change, low, high = bench.change_interval([10, 20, 30], [5, 10, 15])
        self.assertAlmostEqual(change, 0.5)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 0.5)
        self.assertEqual((change, low, high), bench.change_interval([10, 20, 30], [5, 10, 15]))
        change, low, high = bench.change_interval([10, 20], [5, 20])
        self.assertAlmostEqual(change, 1 / 6)
        self.assertEqual((low, high), (0, 0.5))

    def test_same_samples_have_zero_change(self):
        self.assertEqual(bench.change_interval([2, 5, 3, 7], [2, 5, 3, 7]), (0, 0, 0))

    def test_output_comparison(self):
        rows = [{"path": "a.jpg", "score": 0.8}, {"path": "b.jpg", "score": 0.5}]
        self.assertIsNone(bench.output_difference(rows, rows))
        self.assertIsNotNone(bench.output_difference(rows, rows[::-1]))
        self.assertIsNone(bench.output_difference(rows, [rows[0] | {"score": 0.80009}, rows[1]]))
        self.assertIsNotNone(bench.output_difference(rows, [rows[0] | {"score": 0.80011}, rows[1]]))
        self.assertIsNotNone(bench.output_difference(rows, rows[:1]))
        self.assertIsNotNone(bench.output_difference(rows, [rows[0] | {"score": float("nan")}, rows[1]]))

    def test_abba_order(self):
        self.assertEqual([bench.sample_order(i) for i in range(4)], [(0, 1), (1, 0), (0, 1), (1, 0)])

    def test_rss_units(self):
        self.assertEqual(bench.rss_bytes(123, "Darwin"), 123)
        self.assertEqual(bench.rss_bytes(123, "Linux"), 123 * 1024)


class QualityTests(unittest.TestCase):
    def test_quality_metrics(self):
        runs = [
            {"kind": "caption", "relevant": ["a", "b"], "results": [{"path": "a"}, {"path": "x"}, {"path": "b"}]},
            {"kind": "caption", "relevant": ["c"], "results": [{"path": "x"}, {"path": "c"}]},
            {"kind": "category", "intent": "one", "relevant": ["a"], "results": [{"path": "a", "score": 0.8}, {"path": "x", "score": 0.7}]},
            {"kind": "category", "intent": "one", "relevant": ["a"], "results": [{"path": "a", "score": 0.1}]},
            {"kind": "category", "intent": "two", "relevant": ["b"], "results": [{"path": "b", "score": 0.8}]},
        ]
        metrics = quality.evaluate(runs, 0.5)
        self.assertAlmostEqual(metrics["recall_at_1"], 0.25)
        self.assertAlmostEqual(metrics["recall_at_5"], 1)
        self.assertAlmostEqual(metrics["recall_at_10"], 1)
        self.assertAlmostEqual(metrics["mrr_at_10"], 0.75)
        ndcg_first = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(metrics["ndcg_at_10"], (ndcg_first + 1 / math.log2(3)) / 2)
        self.assertAlmostEqual(metrics["absent_false_positive_rate"], 0.25)
        self.assertAlmostEqual(metrics["present_false_negative_rate"], 0.25)

    def test_top_ten_agreement(self):
        reference = [{"id": "one", "results": [{"path": "a"}, {"path": "b"}]},
                     {"id": "two", "results": [{"path": "c"}]}]
        candidate = [{"id": "one", "results": [{"path": "b"}, {"path": "a"}]},
                     {"id": "two", "results": [{"path": "c"}]}]
        self.assertEqual(quality.top10_agreement(reference, candidate), 0.5)
        with self.assertRaises(ValueError):
            quality.top10_agreement(reference, candidate[::-1])


class AwsTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "region": "us-east-1", "subnet": "subnet-1", "security_group": "sg-1",
            "instance_profile": "worker", "bucket": "bench-bucket", "ami": "ami-1",
            "scheduler_role": "arn:aws:iam::123:role/scheduler",
        }
        self.ref = "a" * 40
        self.cand = "b" * 40

    def test_user_data_and_instance_command(self):
        flags = ["--samples", "5", "--scenarios", "all", "--allow-output-changes"]
        command_line = ["python3", "benchmarks/bench.py", "compare", self.ref, self.cand, *flags]
        script = aws.user_data(self.settings, "run-1", self.cand, command_line, 60)
        self.assertEqual(script.splitlines()[1], "shutdown -h +60")
        self.assertEqual(script.splitlines()[2], "export HOME=/root")
        before_home = script.split("export HOME=/root", 1)[0]
        self.assertNotIn("$HOME", before_home)
        self.assertNotIn("${HOME", before_home)
        self.assertIn("$HOME", script)
        self.assertIn("trap finish EXIT", script)
        self.assertIn("s3://bench-bucket/runs/run-1/", script)
        self.assertIn(f"git checkout --detach {self.cand}", script)
        self.assertIn(f"compare {self.ref} {self.cand} --samples 5 --scenarios all --allow-output-changes", script)
        args = aws.instance_command(self.settings, "run-1", "c7a.xlarge", script)
        self.assertEqual(args[args.index("--instance-initiated-shutdown-behavior") + 1], "terminate")
        self.assertEqual(args[args.index("--metadata-options") + 1], "HttpTokens=required")
        tags = json.loads(args[args.index("--tag-specifications") + 1])[0]["Tags"]
        self.assertIn({"Key": "Project", "Value": "visiongrep-benchmark"}, tags)
        self.assertIn({"Key": "RunId", "Value": "run-1"}, tags)
        volume = json.loads(args[args.index("--block-device-mappings") + 1])[0]["Ebs"]
        self.assertEqual(volume, {"VolumeSize": 40, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True})

    def test_script_command_reuses_bootstrap_and_quotes_arguments(self):
        command_line = ["env", "BUCKET=bench-bucket", "bash", "--", "scripts/a file.sh"]
        script = aws.user_data(self.settings, "run-1", self.ref, command_line, 60)
        self.assertIn(f"git checkout --detach {self.ref}", script)
        self.assertIn("python3 benchmarks/bench.py prepare\nenv BUCKET=bench-bucket bash -- 'scripts/a file.sh'", script)
        self.assertIn("trap finish EXIT", script)
        self.assertIn("s3://bench-bucket/runs/run-1/bootstrap.log", script)

    def test_script_dry_run_resolves_ref_and_passes_bucket(self):
        argv = ['bench.py', 'aws-script', 'feature/int8', 'benchmarks/model_contract/aws_coco_int8.sh',
                '--settings', 'settings.json', '--dry-run']
        with patch.object(sys, "argv", argv), \
             patch.object(aws, "settings_from", return_value=self.settings), \
             patch.object(aws, "resolve_remote", return_value=self.ref) as resolve, \
             patch.object(aws, "command") as command, contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.main(), 0)
        resolve.assert_called_once_with("feature/int8")
        command.assert_not_called()
        self.assertIn(f"git checkout --detach {self.ref}", output.getvalue())
        self.assertIn("env BUCKET=bench-bucket bash -- benchmarks/model_contract/aws_coco_int8.sh", output.getvalue())
        self.assertIn("scheduler create-schedule", output.getvalue())

    def test_compare_dry_run_resolves_both_refs_and_passes_flags(self):
        argv = ['bench.py', 'aws-run', 'v0.3.0', 'feature/int8', '--samples', '5',
                '--scenarios', 'all', '--allow-output-changes', '--settings', 'settings.json', '--dry-run']
        with patch.object(sys, "argv", argv), \
             patch.object(aws, "settings_from", return_value=self.settings), \
             patch.object(aws, "resolve_remote", side_effect=[self.ref, self.cand]) as resolve, \
             patch.object(aws, "command") as command, contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.main(), 0)
        self.assertEqual([call.args for call in resolve.call_args_list], [('v0.3.0',), ('feature/int8',)])
        command.assert_not_called()
        self.assertIn(f"git checkout --detach {self.cand}", output.getvalue())
        self.assertIn(f"compare {self.ref} {self.cand} --samples 5 --scenarios all --allow-output-changes", output.getvalue())
        self.assertIn("scheduler create-schedule", output.getvalue())

    def test_schedule_command(self):
        launch = dt.datetime(2026, 1, 2, 3, 4, tzinfo=dt.timezone.utc)
        args, deadline = aws.schedule_command(self.settings, "run-1", "i-1", launch, 60)
        self.assertEqual(deadline, launch + dt.timedelta(minutes=70))
        self.assertEqual(args[args.index("--schedule-expression") + 1], "at(2026-01-02T04:14:00)")
        self.assertEqual(args[args.index("--action-after-completion") + 1], "DELETE")
        target = json.loads(args[args.index("--target") + 1])
        self.assertEqual(target["Arn"], "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances")
        self.assertEqual(json.loads(target["Input"]), {"InstanceIds": ["i-1"]})
        self.assertEqual(target["RetryPolicy"], {"MaximumRetryAttempts": 2, "MaximumEventAgeInSeconds": 300})

    def test_option_bounds_and_burstable_instances(self):
        for minutes in (15, 240):
            aws.validate_options("c7a.xlarge", minutes)
        for minutes in (14, 241):
            with self.assertRaises(ValueError):
                aws.validate_options("c7a.xlarge", minutes)
        for instance_type in ("t3.large", "t4g.xlarge"):
            with self.assertRaises(ValueError):
                aws.validate_options(instance_type, 60)

    def test_compare_options_rejected_before_launch(self):
        for scenarios in ("all", "index", "novel_text,cached_text"):
            aws.validate_compare_options(5, scenarios)
        for samples, scenarios in ((0, "all"), (-1, "all"), (5, ""), (5, "unknown"), (5, "index,index")):
            with self.assertRaises(ValueError):
                aws.validate_compare_options(samples, scenarios)

    def test_remote_reachability(self):
        with patch.object(aws, "command", side_effect=[self.ref, "origin/main", ""]):
            self.assertEqual(aws.resolve_remote("HEAD"), self.ref)
        with patch.object(aws, "command", side_effect=[self.ref, "", "v0.2.0"]):
            self.assertEqual(aws.resolve_remote("HEAD"), self.ref)
        with patch.object(aws, "command", side_effect=[self.ref, "", ""]):
            with self.assertRaisesRegex(ValueError, "not reachable"):
                aws.resolve_remote("HEAD")


if __name__ == "__main__":
    unittest.main()
