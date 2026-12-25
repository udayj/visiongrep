"""Offline threshold calibration on simulated image folders."""

import hashlib
import math
import random
import sys
from collections import Counter, namedtuple
from statistics import median


SCENARIOS = {
    'absent-200': (200, 0), 'absent-50': (50, 0), 'absent-10': (10, 0),
    'needle-200': (200, 1), 'needle-50': (50, 1), 'needle-10': (10, 1),
    'sparse-200': (200, 5), 'dense-50': (50, 25), 'dominant-50': (50, 45),
}


def collect(sha, state, queries, run):
    images = sorted(row['file_name'] for row in state['rows'])
    references = {}
    for query in queries:
        if query['kind'] == 'category' and len(query['relevant']) >= 4:
            references.setdefault(query['intent'], sorted(query['relevant']))
    jobs = [(q, None) for q in queries]
    for intent, (reference, *others) in references.items():
        jobs.append((dict(id=f'image-{intent}', intent=intent, kind='image', relevant=others), reference))

    rows = []
    for i, (query, reference) in enumerate(jobs, 1):
        print(f'calibration {sha[:12]}: {i}/{len(jobs)}', file=sys.stderr, end='\r', flush=True)
        args = {'image': state['images'] / reference} if reference else {'query': query['query']}
        results = run(state, top=len(images), **args)['results']
        scores = {item['path']: item['score'] for item in results}
        if len(results) != len(images) - bool(reference) or scores.keys() != set(images) - {reference}:
            raise ValueError(f"unexpected calibration results for {query['id']}: {len(results)} images")
        row = {key: query[key] for key in ('id', 'intent', 'kind', 'relevant')}
        rows.append(row | dict(modality='image' if reference else 'text',
                               scores=[scores.get(name) for name in images]))
    print(file=sys.stderr)
    return dict(images=images, queries=rows)


Folder = namedtuple('Folder', 'top position med mad')


def training_intents(queries):
    intents = {q['intent'] for q in queries}
    ordered = sorted(intents, key=lambda intent: hashlib.sha256(intent.encode()).digest())
    return set(ordered[:len(ordered) * 7 // 10])


def sample(relevant, unrelated, size, count, seed):
    rng = random.Random(seed)
    return rng.sample(relevant, count) + rng.sample(unrelated, size - count)


def summarize(scores, columns, relevant):
    ranked = sorted(columns, key=lambda i: (-scores[i], i))
    values = [scores[i] for i in ranked]
    med = median(values)
    position = next((p for p, i in enumerate(ranked[:10]) if i in relevant), None)
    return Folder(values[:10], position, med, median(abs(s - med) for s in values))


def unrelated_columns(images, query, matches, categories):
    scores = query['scores']
    shared = set()
    if query['modality'] == 'image':
        shared = categories[images[scores.index(None)]]
    return [i for i, name in enumerate(images) if i not in matches and scores[i] is not None
            and (not shared or shared.isdisjoint(categories[name]))]


def simulate(matrix, categories):
    training = training_intents(matrix['queries'])
    train, test = {}, {}
    skipped, zeros = Counter(), Counter()
    for query in matrix['queries']:
        intent = query['intent']
        split = train if intent in training else test
        names = set(query['relevant'])
        relevant = [i for i, name in enumerate(matrix['images']) if name in names]
        matches = set(relevant)
        scores = query['scores']
        unrelated = unrelated_columns(matrix['images'], query, matches, categories)
        scenarios = split.setdefault(query['modality'], {})
        for name, (size, count) in SCENARIOS.items():
            if not count and query['kind'] == 'caption':
                continue
            if len(relevant) < count or len(unrelated) < size - count:
                skipped[name] += 1
                continue
            group = scenarios.setdefault(name, {}).setdefault(intent, [])
            for seed in range(5):
                columns = sample(relevant, unrelated, size, count, seed)
                folder = summarize(scores, columns, matches)
                group.append(folder)
                zeros[name] += folder.mad == 0
    return train, test, skipped, zeros


def fixed(folder):
    return 0.25


def raw(folder, t):
    return t


def robust_z(folder, k):
    if folder.mad == 0:
        return math.inf
    return folder.med + k * 1.4826 * folder.mad


def floor_z(folder, t, k):
    return max(t, robust_z(folder, k))


def metrics(folder, cutoff):
    n = 0
    for score in folder.top:
        if score < cutoff:
            break
        n += 1
    hit = folder.position is not None and folder.position < n
    return n, hit, folder.position + 1 if hit else n


def weighted(scenarios):
    return {name: [(folder, 1 / (len(intents) * len(group)))
                   for group in intents.values() for folder in group]
            for name, intents in scenarios.items()}


def evaluate(rows, cutoff, params=()):
    false_matches, hits, inspections = [], [], []
    for name, folders in rows.items():
        present = SCENARIOS[name][1] > 0
        rate = inspected = 0
        for folder, weight in folders:
            n, hit, count = metrics(folder, cutoff(folder, *params))
            rate += weight * (hit if present else n > 0)
            inspected += weight * count
        (hits if present else false_matches).append(rate)
        inspections.append(inspected)
    return tuple(sum(values) / len(values) if values else None
                 for values in (false_matches, hits, inspections))


def select(candidates, budget):
    eligible = [(-round(hits, 9), round(inspections, 9), params)
                for params, (false, hits, inspections) in candidates
                if round(false, 9) <= budget]
    return min(eligible)[2] if eligible else None


def tune(rows, modality):
    thresholds = range(-5, 41) if modality == 'text' else range(30, 101)
    ts = [i / 100 for i in thresholds]
    ks = [i / 4 for i in range(41)]
    choices = [('unfiltered', None, lambda f: -math.inf, ()), ('fixed', None, fixed, ())]

    def add(label, cutoff, grid):
        candidates = [(params, evaluate(rows, cutoff, params)) for params in grid]
        for budget in (0.05, 0.10, 0.25):
            choices.append((f'{label} @{budget:.0%}', budget, cutoff, select(candidates, budget)))

    add('raw', raw, [(t,) for t in ts])
    add('robust-z', robust_z, [(k,) for k in ks])
    add('floor+z', floor_z, [(t, k) for t in ts for k in ks])
    return choices


def tables(modality, choices, test):
    rows = weighted(test)
    print(f'\n{modality} (test split)')
    print(f'{"strategy":16} {"parameters":16} {"false match":>11} {"useful hit":>11} {"inspections":>12}')
    for label, _, cutoff, params in choices:
        if params is None:
            print(f'{label:16} n/a')
            continue
        keys = 'k' if cutoff is robust_z else 'tk'
        description = ' '.join(f'{key}={v:.2f}' for key, v in zip(keys, params)) or '-'
        if cutoff is fixed:
            description = 't=0.25'
        false, hits, inspections = evaluate(rows, cutoff, params)
        print(f'{label:16} {description:16} {false:11.2%} {hits:11.2%} {inspections:12.3f}')

    for name, (_, count) in SCENARIOS.items():
        print(f'\n{modality} {name} (intents={len(test.get(name, {}))})')
        print(f'{"strategy":16} {"useful hit" if count else "false match":>11} {"inspections":>12}')
        for label, budget, cutoff, params in choices:
            if budget not in (None, 0.10):
                continue
            if params is None or name not in rows:
                print(f'{label:16} n/a')
                continue
            false, hits, inspections = evaluate({name: rows[name]}, cutoff, params)
            print(f'{label:16} {hits if count else false:11.2%} {inspections:12.3f}')


def report(sha, matrix, categories):
    counts = Counter(q['kind'] for q in matrix['queries'])
    train, test, skipped, zeros = simulate(matrix, categories)
    print(f'revision {sha}')
    print(f"queries: {counts['caption']} caption, {counts['category']} category, {counts['image']} image")
    print(f'\n{"scenario":16} {"size":>5} {"relevant":>9} {"skipped":>8} {"MAD=0":>8}')
    for name, (size, count) in SCENARIOS.items():
        print(f'{name:16} {size:5} {count:9} {skipped[name]:8} {zeros[name]:8}')
    for modality in ('text', 'image'):
        print(f'calibration {sha[:12]}: tuning {modality}', file=sys.stderr)
        tables(modality, tune(weighted(train[modality]), modality), test[modality])
