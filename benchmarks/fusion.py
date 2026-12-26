"""Offline ranking of combined COCO queries."""

from collections import namedtuple
from statistics import mean, median

if __package__:
    from . import calibration
else:
    import calibration


KINDS = ('and', 'not', 'image+text', 'image-not')
NEGATIVE = ('not', 'image-not')
SUMS = ('raw-sum', 'z-sum')
Task = namedtuple('Task', 'intent a b relevant')
Terms = namedtuple('Terms', 'a b za zb relevant')


def tasks(kind, members, references):
    eligible = []
    for a, images in members.items():
        if kind.startswith('image'):
            if a not in references:
                continue
            images = images - {references[a]}
        for b, others in members.items():
            if a == b or (kind == 'and' and a > b):
                continue
            both, only_a = images & others, images - others
            if len(only_a) < 3 or len(others - members[a]) < 3:
                continue
            if kind in NEGATIVE:
                if len(both) * 3 < len(images):
                    continue
            elif len(both) < 3:
                continue
            relevant = only_a if kind in NEGATIVE else both
            eligible.append(Task(f'{kind}:{a}:{b}', a, b, relevant))
    training = calibration.training_intents(dict(intent=t.intent) for t in eligible)
    train = [t for t in eligible if t.intent in training]
    test = [t for t in eligible if t.intent not in training]
    return len(eligible), train, test


def prepare(matrix, queries, rows):
    categories = {q['category_id']: q for q in queries if q['kind'] == 'category'
                  and q['query'] == f"a photo containing {q['category']}"}
    scores = {q['id']: q['scores'] for q in matrix['queries']}
    text = {a: scores[q['id']] for a, q in categories.items()}
    images = {a: scores[key] for a, q in categories.items()
              if (key := f"image-{q['intent']}") in scores}
    references = {a: matrix['images'][values.index(None)] for a, values in images.items()}
    members = {a: set() for a in categories}
    for row in rows:
        for a in row['category_ids']:
            members[a].add(row['file_name'])
    groups = {kind: tasks(kind, members, references) for kind in KINDS}
    phrases = []
    for kind, join in [('and', 'and'), ('not', 'without')]:
        _, train, test = groups[kind]
        for task in train + test:
            a, b = categories[task.a]['category'], categories[task.b]['category']
            phrases.append(dict(id=task.intent, intent=task.intent, kind='phrase',
                                query=f'a photo containing {a} {join} {b}', relevant=sorted(task.relevant)))
    return groups, phrases, text, images


def robust_z(scores):
    center = median(scores)
    scale = 1.4826 * median(abs(s - center) for s in scores)
    if not scale:
        raise ValueError('cannot compute robust z-scores with zero MAD')
    return [(s - center) / scale for s in scores]


def terms(names, a, b, relevant):
    # collect() orders columns by filename. Preserve that order for ranking ties.
    columns = [i for i, score in enumerate(a) if score is not None]
    left = [a[i] for i in columns]
    right = [b[i] for i in columns]
    matches = {j for j, i in enumerate(columns) if names[i] in relevant}
    return Terms(left, right, robust_z(left), robust_z(right), matches)


def combine(pair, method, weight):
    a, b = (pair.a, pair.b) if method == 'raw-sum' else (pair.za, pair.zb)
    return [x + weight * y for x, y in zip(a, b)]


def metrics(scores, relevant):
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:10]
    hits = [p for p, i in enumerate(top, 1) if i in relevant]
    return int(bool(hits)), len(hits) / 10, hits[0] if hits else 10


def tune(train, method):
    def hits(w):
        return sum(metrics(combine(pair, method, -w), pair.relevant)[0] for pair in train)
    return max((0.25, 0.5, 1.0), key=hits)


def evaluate(pair, weights, phrase):
    scores = {method: combine(pair, method, -weights[method] if weights else 1) for method in SUMS}
    if phrase is not None:
        scores['phrase'] = phrase
    results = {name: metrics(values, pair.relevant) for name, values in scores.items()}
    oracle = max(results.values(), key=lambda row: row[0])
    results['A only'] = metrics(pair.a, pair.relevant)
    results['B only'] = metrics(pair.b, pair.relevant)
    results['oracle'] = oracle
    return results


def paired_counts(results, method):
    differences = [row[method][0] - row['raw-sum'][0] for row in results]
    return differences.count(1), differences.count(-1), differences.count(0)


def report(sha, names, groups, text, images, phrases):
    if phrases['images'] != names:
        raise ValueError('phrase and calibration image columns differ')
    phrase_scores = {q['id']: q['scores'] for q in phrases['queries']}
    print(f'revision {sha}')
    tables = {}
    for kind, (eligible, train, test) in groups.items():
        first = images if kind.startswith('image') else text

        def pair(task):
            return terms(names, first[task.a], text[task.b], task.relevant)

        weights = {}
        print(f'{kind}: eligible={eligible} kept={len(train) + len(test)} test={len(test)}')
        if kind in NEGATIVE:
            training = [pair(task) for task in train]
            weights = {method: tune(training, method) for method in SUMS}
            for method, w in weights.items():
                print(f'  {method} w={w}')
        tables[kind] = [evaluate(pair(task), weights, phrase_scores.get(task.intent)) for task in test]

    print('oracle: hit@10 upper bound. Precision and inspections come from the hit@10 winner for each task '
          '(ties go to the first non-baseline method listed).')
    for kind, results in tables.items():
        print(f'\n{kind}')
        print(f'{"method":12} {"hit@10":>8} {"precision@10":>13} {"inspections":>12}')
        for method in results[0]:
            hit, precision, inspected = map(mean, zip(*(r[method] for r in results)))
            print(f'{method:12} {hit:8.4f} {precision:13.4f} {inspected:12.4f}')
        for method in ('z-sum', 'phrase'):
            if method in results[0]:
                wins, losses, ties = paired_counts(results, method)
                print(f'{method} vs raw-sum: wins {wins}, losses {losses}, ties {ties}')
