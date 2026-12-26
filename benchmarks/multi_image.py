"""Offline COCO rankings from cached image-to-image cosines."""

import math
import random
from collections import namedtuple
from itertools import combinations
from statistics import mean

if __package__:
    from . import calibration, fusion
else:
    import calibration
    import fusion


Task = namedtuple('Task', 'intent refs relevant labels')
WEIGHTS = (0.25, 0.5, 1.0)


def collect(state, run):
    names = {row['file_name'] for row in state['rows']}
    matrix = {}
    for name in sorted(names):
        results = run(state, image=state['images'] / name, top=len(names))['results']
        scores = {item['path']: item['score'] for item in results}
        if len(results) != len(names) - 1 or scores.keys() != names - {name}:
            raise ValueError(f'unexpected image results for {name}: {len(results)} images')
        matrix[name] = scores
    return matrix


def tasks(kind, members, categories, k):
    for a, images in members.items():
        ordered = sorted(images)
        if kind == 'same':
            if len(images) >= 6:
                rng = random.Random(f'{a}-{k}')
                for draw in range(10):
                    refs = rng.sample(ordered, k)
                    yield Task(f'same:{a}:{k}:{draw}', refs, images.difference(refs), {a})
            continue
        refs = ordered[:k]
        remaining = images.difference(refs)
        for b, others in members.items():
            if a == b or not others:
                continue
            other = min(others)
            if kind == 'mixed':
                if a > b or len(remaining) < 3 or len(others) < 4:
                    continue
                if not categories[refs[0]].isdisjoint(categories[other]):
                    continue
                relevant = remaining | (others - {other})
            else:
                relevant = remaining - others
                if other in images or not relevant or len(remaining & others) * 3 < len(remaining):
                    continue
            yield Task(f'{kind}:{a}:{b}', refs + [other], relevant, {a, b})


def aggregate(rows):
    raw = [sum(values) / len(rows) for values in zip(*rows)]
    return raw, [max(values) for values in zip(*rows)]


def normalized(matrix, refs, raw):
    cross = sum(matrix[a][b] for a, b in combinations(refs, 2))
    scale = math.sqrt(len(refs) + 2 * cross) / len(refs)
    return [score / scale for score in raw]


def record_thresholds(thresholds, task, names, relevant, categories, rules):
    shared = set.union(*(categories[ref] for ref in task.refs))
    unrelated = [i for i, name in enumerate(names) if shared.isdisjoint(categories[name])]
    for label, rows in rules.items():
        related, other = thresholds.setdefault((len(task.refs), label), ([], []))
        for scores in rows:
            related.extend(scores[i] >= 0.60 for i in relevant)
            other.extend(scores[i] >= 0.60 for i in unrelated)


def evaluate(kind, task, matrix, categories, thresholds):
    # Collection inserts rows in filename order, which breaks ranking ties.
    names = [name for name in matrix if name not in task.refs]
    rows = [[matrix[ref][name] for name in names] for ref in task.refs]
    relevant = {i for i, name in enumerate(names) if name in task.relevant}
    if kind == 'unlike':
        left, right, negative = rows
        positive = [(x + y) / 2 for x, y in zip(left, right)]
        results = {}
        for w in (0, *WEIGHTS):
            scores = [x - w * y for x, y in zip(positive, negative)]
            results[w] = fusion.metrics(scores, relevant)
        return results

    raw, best = aggregate(rows)
    if kind == 'same':
        rules = {'single': rows, 'mean raw': [raw],
                 'normalized': [normalized(matrix, task.refs, raw)], 'max': [best]}
        record_thresholds(thresholds, task, names, relevant, categories, rules)
        singles = [fusion.metrics(row, relevant) for row in rows]
        return {'single': tuple(map(mean, zip(*singles))), 'mean': fusion.metrics(raw, relevant),
                'max': fusion.metrics(best, relevant)}

    methods = {'mean': raw, 'max': best, 'A only': rows[0], 'B only': rows[1]}
    results = {}
    for method, scores in methods.items():
        top = sorted(range(len(names)), key=scores.__getitem__, reverse=True)[:10]
        labels = set.union(*(categories[names[i]] for i in top))
        results[method] = fusion.metrics(scores, relevant) + (int(task.labels <= labels),)
    return results


def print_table(test, mixed):
    extra = '     both@10' if mixed else ''
    print(f'{"method":12} {"hit@10":>8} {"precision@10":>13} {"inspections":>12}{extra}')
    for method in test[0]:
        columns = zip(*(row[method] for row in test))
        hit, precision, inspected, *both = map(mean, columns)
        extra = f' {both[0]:11.4f}' if both else ''
        print(f'{method:12} {hit:8.4f} {precision:13.4f} {inspected:12.4f}{extra}')


def report(sha, matrix, members, categories):
    print(f'revision {sha}')
    thresholds = {}
    for kind, k in [('same', 2), ('same', 3), ('mixed', 1), ('unlike', 2)]:
        eligible = list(tasks(kind, members, categories, k))
        train = set()
        if kind == 'unlike':
            train = calibration.training_intents(dict(intent=t.intent) for t in eligible)
        test = [evaluate(kind, t, matrix, categories, thresholds)
                for t in eligible if t.intent not in train]
        title = f'same k={k}' if kind == 'same' else kind
        print(f'\n{title}: eligible={len(eligible)} test={len(test)}')
        if kind == 'unlike':
            training = [evaluate(kind, t, matrix, categories, thresholds)
                        for t in eligible if t.intent in train]
            weight = max(WEIGHTS, key=lambda w: sum(r[w][0] for r in training))
            print(f'w={weight}')
            test = [{'like only': r[0], 'unlike': r[weight],
                     'oracle': max((r[w] for w in WEIGHTS), key=lambda row: row[0])} for r in test]
        print_table(test, mixed=kind == 'mixed')
        if kind == 'same':
            diff = [r['max'][1] - r['mean'][1] for r in test]
            better = sum(d > 0 for d in diff)
            worse = sum(d < 0 for d in diff)
            print(f'max vs mean precision@10: better {better}, worse {worse}, ties {diff.count(0)}')
        if kind == 'unlike':
            diff = [r['unlike'][0] - r['like only'][0] for r in test]
            print(f'unlike vs like only: wins {diff.count(1)}, losses {diff.count(-1)}, ties {diff.count(0)}')

    print('\nk score       related accepted  unrelated accepted')
    for (k, label), (related, other) in thresholds.items():
        print(f'{k} {label:10} {mean(related):16.4f} {mean(other):19.4f}')
