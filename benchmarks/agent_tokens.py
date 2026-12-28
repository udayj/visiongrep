"""Measure agent photo searches on manually reviewed COCO tasks."""
import datetime
import json
import os
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

MODELS = {'codex': 'gpt-6-luna', 'claude': 'claude-sonnet-5-6'}
BUDGET = 3
SEARCH = ('Use visiongrep "<query>" photos --json --top N to search by content. '
          'Exit code 1 means no match. Open candidate images to verify before answering.')
NOTES = {
    'A': 'Work in the current directory.',
    'B': SEARCH,
    'C': SEARCH + ' Add --contact-sheet sheet.png to get a numbered grid (N up to 36). '
                  'Read the sheet to check candidates by result number, then open only your picks.',
}


@dataclass(frozen=True)
class Task:
    request: str
    ids: tuple[int, ...]

    @property
    def answers(self):
        return {f'photos/{i:012}.jpg' for i in self.ids}

    @property
    def prompt(self):
        return (f'Look in photos/. {self.request} Return paths relative to the current directory. '
                'Finish with one line of JSON: {"paths": [...]}, empty for none ({"paths": []}).')


PILOT = {
    'buses': Task('Find all photos showing a double-decker bus.', (249219, 90208, 148508)),
    'cats': Task('Find all photos of a cat next to an open laptop.', (403817, 312213, 78420, 112798)),
    'hydrant': Task('Find all photos of water gushing from a fire hydrant.', (273198,)),
    'elephant': Task('Find all photos of an elephant wearing a patterned red blanket.', (232244,)),
    'zebras': Task('Which shot shows two zebras side by side, both facing directly away '
                   'from the camera, with their backsides filling the frame?', (17115,)),
    'penguins': Task('Find all photos showing a penguin.', ()),
}


HEAVY = {
    'pizza': Task('Find every pizza photo with a slice on a glossy black plate on a dark '
                  'placemat patterned with short white dashes.', (173004,)),
    'tennis': Task('Find every tennis photo where a player in a white visor is crouching '
                   'very low on grass to hit the ball with both hands.', (179487,)),
    'skiing': Task('Find every skiing photo where the airborne skier has bright yellow '
                   'pants and a green jacket with dark sleeves.', (164885,)),
}


def album(subject, ids):
    return Task(f"Find every photo that contains {subject}. I'm putting them in an album, "
                "so include every one and nothing else.", ids)


# Visually reviewed COCO IDs, in plain-query rank order.
ALBUMS = {
    'pizza-album': album('pizza', (
        173004, 12576, 232489, 174123, 389109, 246436, 256916, 565597, 189752, 279541,
        451693, 92660, 160012, 179141, 91406, 337498, 212166, 306700, 296222,
    )),
    'cat-album': album('a cat', (
        411665, 112798, 312213, 227044, 78420, 284623, 329319, 320554, 558073,
        403817, 469067, 222235, 402473, 530099, 189806, 47121, 540928, 269314,
    )),
    'skateboard-album': album('a skateboard', (
        559160, 13546, 576566, 361506, 373315, 229553, 448365, 146831, 132703, 439854,
        414385, 544052,
    )),
}
TASKS = PILOT | HEAVY | ALBUMS


def subset(rows, size):
    if size == 500:
        return rows
    required = {i for task in TASKS.values() for i in task.ids}
    others = [r for r in rows if r['id'] not in required]
    selected = random.Random(16).sample(others, size - len(required))
    return sorted([r for r in rows if r['id'] in required] + selected, key=lambda r: r['id'])


def add_flags(p):
    p.add_argument('--agent', choices=MODELS, default='codex')
    p.add_argument('--model')
    p.add_argument('--timeout', type=int, default=900, help='seconds per trial')
    p.add_argument('--token-limit', type=int, help='cumulative token guard for this invocation')
    p.add_argument('--trial-python', type=Path, help='expose this Pillow-enabled interpreter as python3')
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=['buses'])
    p.add_argument('--conditions', nargs='+', choices=NOTES, default=list(NOTES))
    p.add_argument('--sizes', nargs='+', type=int, choices=[100, 500], default=[100])
    p.add_argument('--repetitions', type=int, default=1)
    p.add_argument('--a-tasks', nargs='+', choices=TASKS, help='subset of --tasks for A')
    p.add_argument('--a-repetitions', type=int)
    p.add_argument('--dry-run', action='store_true')


@dataclass(frozen=True)
class Trial:
    task: str
    size: int
    condition: str
    rep: int

    def __str__(self):
        return f'{self.task}-{self.size}-{self.condition}-{self.rep}'


def plan(args):
    if args.timeout < 1 or (args.token_limit is not None and args.token_limit < 1):
        raise ValueError('timeout and token limit must be positive')
    a_reps = args.repetitions if args.a_repetitions is None else args.a_repetitions
    if min(a_reps, args.repetitions) < 1:
        raise ValueError('repetitions must be positive')
    if args.a_tasks and not set(args.a_tasks) <= set(args.tasks):
        raise ValueError('--a-tasks must be a subset of --tasks')
    trials = []
    for task in args.tasks:
        for size in args.sizes:
            for condition in args.conditions:
                if condition == 'A' and (size == 500 or task not in (args.a_tasks or args.tasks)):
                    continue
                reps = a_reps if condition == 'A' else args.repetitions
                trials.extend(Trial(task, size, condition, i + 1) for i in range(reps))
    if not trials or len(set(trials)) != len(trials):
        raise ValueError('empty or duplicate trials (A only runs at 100)')
    return trials


TOKENS = ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens')


def score(answer, expected, cwd):
    try:
        paths = json.loads(answer.strip().splitlines()[-1])['paths']
    except (ValueError, IndexError, KeyError, TypeError):
        return None
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        return None
    found = {os.path.relpath(cwd / p, cwd) if p and '\0' not in p else '' for p in paths}
    if not expected:
        return {'none': int(not found)}
    hits = len(found & expected)
    return {'precision': hits / len(found) if found else 0, 'recall': hits / len(expected)}


def parse(lines, expected, cwd):
    first_input = None
    turns = {}
    models = set()
    reads = calls = tools = 0
    result = {}
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            # A killed CLI can leave a partial line. Preserve the transcript and mark it failed.
            result = {}
            break
        if event['type'] == 'result':
            result = event
        if event['type'] != 'assistant':
            continue
        msg = event['message']
        if msg.get('model') and msg['model'] != '<synthetic>':
            models.add(msg['model'])
        # Parallel tool blocks can share an assistant message and its usage.
        if msg.get('usage'):
            if first_input is None:
                first_input = sum(msg['usage'].get(k, 0) for k in TOKENS if k != 'output_tokens')
            turns[msg['id']] = sum(msg['usage'].get(k, 0) for k in TOKENS)
        for block in msg['content']:
            if block['type'] != 'tool_use':
                continue
            tools += 1
            params = block['input']
            if block['name'] == 'Read':
                suffix = Path(params.get('file_path', '')).suffix.lower()
                reads += suffix in {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.tiff', '.heic'}
            if block['name'] == 'Bash':
                calls += len(re.findall(r'(?:^|[;&|\n(])\s*(?:\S*/)?visiongrep(?=\s|$)',
                                        params.get('command', '')))
    outcome = {'error_max_turns': 'turn cap', 'error_max_budget_usd': 'budget cap'}.get(
        result.get('subtype'), 'error')
    scores = {}
    if result.get('subtype') == 'success' and not result.get('is_error'):
        scores = score(result.get('result', ''), expected, cwd) or {}
        if scores and result.get('usage'):
            outcome = 'completed'
    usage = result.get('usage', {})
    counts = {k: usage.get(k, 0) if usage else None for k in TOKENS}
    record = dict(counts, **scores, total=sum(counts.values()) if usage else None,
                  usd=result.get('total_cost_usd'), turns=result.get('num_turns'),
                  duration_ms=result.get('duration_ms'), reads=reads, calls=calls, tools=tools,
                  model=', '.join(sorted(models or result.get('modelUsage', {}))) or 'unknown',
                  turn_tokens=list(turns.values()), outcome=outcome, result=result)
    overhead(record, first_input)
    return record


def authentication(agent):
    if agent == 'codex':
        status = subprocess.run(['codex', 'login', 'status'], text=True, capture_output=True, check=True)
        auth = (status.stderr + status.stdout).strip().splitlines()[-1]
        print(auth, file=sys.stderr)
        return auth
    if not shutil.which('claude'):
        raise ValueError('Claude Code is required')
    if os.environ.get('ANTHROPIC_API_KEY'):
        auth = 'ANTHROPIC_API_KEY'
    else:
        status = subprocess.run(['claude', '--safe-mode', 'auth', 'status'],
                                text=True, capture_output=True)
        info = json.loads(status.stdout)
        if not info.get('loggedIn') or info.get('authMethod') != 'claude.ai':
            raise ValueError('no Claude subscription login or ANTHROPIC_API_KEY available')
        auth = 'Claude subscription login'
    print(f'Authentication: {auth}', file=sys.stderr, flush=True)
    return auth


def environment(root, condition, python=None):
    env = {k: os.environ[k] for k in ('HOME', 'USER', 'LANG') if k in os.environ}
    paths = [str(root)]
    if python:
        (root / 'python3').symlink_to(python.absolute())
    for i, entry in enumerate(os.get_exec_path()):
        directory = Path(entry).absolute()
        if condition == 'A' and (directory / 'visiongrep').is_file():
            # Keep sibling tools (including Cargo) at their original PATH priority.
            filtered = root / f'bin-{i}'
            filtered.mkdir()
            for tool in directory.iterdir():
                if tool.name != 'visiongrep' and tool.is_file() and os.access(tool, os.X_OK):
                    (filtered / tool.name).symlink_to(tool)
            directory = filtered
        paths.append(str(directory))
    env.update(PATH=os.pathsep.join(paths), SHELL='/bin/bash',
               XDG_CACHE_HOME=str(root / 'cache'))
    return env


def check_tools(env, cwd, condition, require_pillow):
    checks = {}
    for cmd in ('command -v visiongrep', 'command -v python3', 'python3 -c "import PIL"',
                'command -v magick', 'command -v montage', 'command -v convert'):
        result = subprocess.run(['/bin/sh', '-c', cmd], cwd=cwd, env=env, capture_output=True, text=True)
        output = (result.stdout + result.stderr).strip()
        checks[cmd] = {'exit': result.returncode, 'output': output}
        print(f'{condition} {cmd} [{result.returncode}] {output}', file=sys.stderr)
    found = checks['command -v visiongrep']['exit'] == 0
    if found != (condition != 'A'):
        raise ValueError(f'unexpected visiongrep availability for {condition}')
    if require_pillow and checks['python3 -c "import PIL"']['exit']:
        raise ValueError('trial Python cannot import Pillow')
    return checks


def codex_usage(thread):
    # exec reports aggregate usage. Read only this thread's per-call counters.
    sessions = Path.home() / '.codex/sessions'
    path = next(sessions.glob(f'*/*/*/rollout-*-{thread}.jsonl'), None)
    calls = []
    model = None
    if path:
        with path.open() as lines:
            for line in lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    # Timeout can interrupt a session write.
                    break
                payload = event['payload']
                if event['type'] == 'turn_context':
                    model = payload.get('model')
                if payload.get('type') == 'token_count' and payload.get('info'):
                    calls.append(payload['info']['last_token_usage'])
    return model, calls


def overhead(record, first_input):
    record['first_input'] = first_input
    record['above'] = None
    if first_input is not None and record['total'] is not None:
        record['above'] = record['total'] - len(record['turn_tokens']) * first_input


def parse_codex(lines, expected, cwd, last_message):
    thread = None
    result = {}
    answer = ''
    reads = calls = tools = 0
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            break
        if event['type'] == 'thread.started':
            thread = event['thread_id']
        if event['type'] == 'turn.completed':
            result = event
        if event['type'] != 'item.completed':
            continue
        item = event['item']
        if item['type'] == 'agent_message':
            answer = item['text']
        elif item['type'] == 'command_execution':
            tools += 1
            calls += len(re.findall(r"(?<![\w.-])visiongrep(?=\s)", item['command']))
        elif item['type'] == 'tool_call' and item['tool'] == 'view_image':
            reads += 1
            tools += 1
    usage = result.get('usage') or {}
    model, messages = codex_usage(thread) if thread else (None, [])
    total = None
    if 'input_tokens' in usage and 'output_tokens' in usage:
        total = usage['input_tokens'] + usage['output_tokens']
    cached = usage.get('cached_input_tokens', 0)
    scores = {}
    turns = [m['total_tokens'] for m in messages]
    outcome = 'error'
    if turns and sum(turns) == total and answer and answer.strip() == last_message.strip():
        scores = score(answer, expected, cwd) or {}
        outcome = 'completed' if scores else 'invalid answer'
    record = dict(scores, total=total, input_tokens=usage['input_tokens'] - cached if total else None,
                  output_tokens=usage.get('output_tokens'), cache_read_input_tokens=cached,
                  cache_creation_input_tokens=usage.get('cache_write_input_tokens'),
                  model=model or 'unknown', turns=len(turns), turn_tokens=turns, usage_by_call=messages,
                  tools=tools, calls=calls, reads=reads, thread=thread, answer=answer, result=result,
                  outcome=outcome)
    overhead(record, messages[0]['input_tokens'] if messages else None)
    return record


def execute(command, cwd, env, prompt, timeout, out, err):
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=out, stderr=err,
                          text=True, start_new_session=True) as child:
        try:
            child.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            return 'timeout', child.returncode
        return 'error' if child.returncode else 'completed', child.returncode


def trial_run(trial, rows, cache, binary, raw, args):
    task = TASKS[trial.task]
    with tempfile.TemporaryDirectory(prefix='vg-', dir='/tmp') as tmp:
        root = Path(tmp).resolve()
        cwd = root / 'work'
        photos = cwd / 'photos'
        photos.mkdir(parents=True)
        for row in subset(rows, trial.size):
            shutil.copyfile(cache / 'objects' / row['sha256'], photos / row['file_name'])
        env = environment(root, trial.condition, args.trial_python)
        index_s = None
        if trial.condition != 'A':
            models = root / 'cache/visiongrep/models'
            models.mkdir(parents=True)
            for artifact in json.loads((Path(__file__).parent / 'artifacts.json').read_text()):
                shutil.copyfile(cache / 'objects' / artifact['sha256'], models / artifact['name'])
            shutil.copy2(binary, root / 'visiongrep')
        checks = check_tools(env, cwd, trial.condition, args.trial_python is not None)
        if trial.condition != 'A':
            start = time.monotonic()
            subprocess.run(['visiongrep', 'index', 'photos', '--no-server'], cwd=cwd, env=env, check=True)
            index_s = time.monotonic() - start

        prompt = None
        if args.agent == 'codex':
            last = raw / f'{trial}.txt'
            prompt = NOTES[trial.condition] + '\n' + task.prompt
            command = [shutil.which('codex'), 'exec', '--json', '-m', args.model,
                       '-c', 'model_reasoning_effort="low"', '--sandbox', 'workspace-write',
                       '--skip-git-repo-check', '-C', str(cwd), '--output-last-message', str(last),
                       '--ignore-user-config', '--no-subagents', '-c', 'allow_login_shell=false',
                       '-c', 'shell_environment_policy.set.PATH=' + json.dumps(env['PATH'])]
            if index_s is not None:
                command.extend(['--add-dir', env['XDG_CACHE_HOME']])
        else:
            env.update(CLAUDE_BASH_NO_LOGIN='1', CLAUDE_CODE_DISABLE_AUTO_MEMORY='1')
            if os.environ.get('ANTHROPIC_API_KEY'):
                env['ANTHROPIC_API_KEY'] = os.environ['ANTHROPIC_API_KEY']
            sandbox = {
                'enabled': True, 'failIfUnavailable': True, 'allowUnsandboxedCommands': False,
                'filesystem': {
                    'denyRead': ['/'],
                    'allowRead': [str(root), '/bin', '/sbin', '/usr', '/lib', '/lib64', '/dev',
                                  '/System', '/Library/Developer', '/private/etc', '/etc'],
                    'allowWrite': [env['XDG_CACHE_HOME']],
                },
                'network': {'allowedDomains': []},
            }
            if args.trial_python:
                sandbox['filesystem']['allowRead'].append(str(args.trial_python.resolve().parent.parent))
            command = [shutil.which('claude'), '-p', task.prompt, '--model', args.model,
                       '--max-turns', '40', '--max-budget-usd', str(BUDGET),
                       '--output-format', 'stream-json', '--verbose', '--no-session-persistence',
                       '--safe-mode', '--restricted', '--disable-slash-commands', '--strict-mcp-config',
                       '--tools', 'Read,Bash', '--allowedTools', 'Read,Bash', '--permission-mode', 'dontAsk',
                       '--settings', json.dumps({'sandbox': sandbox}), '--append-system-prompt', NOTES[trial.condition]]
            if env.get('ANTHROPIC_API_KEY'):
                command.append('--bare')
        stream = raw / f'{trial}.jsonl'
        with stream.open('w') as out, (raw / f'{trial}.stderr').open('w') as err:
            start = time.monotonic()
            status, code = execute(command, cwd, env, prompt, args.timeout, out, err)
            wall_s = time.monotonic() - start
        with stream.open() as lines:
            if args.agent == 'codex':
                record = parse_codex(lines, task.answers, cwd, last.read_text() if last.exists() else '')
            else:
                record = parse(lines, task.answers, cwd)
        if status == 'timeout' or (code and record['outcome'] not in ('turn cap', 'budget cap')):
            record['outcome'] = status
        record.update(vars(trial), wall_s=wall_s, index_s=index_s, exit_code=code,
                      agent=args.agent, requested_model=args.model, tool_checks=checks,
                      prompt=task.prompt, answers=sorted(task.answers), note=NOTES[trial.condition])
        (raw / f'{trial}.json').write_text(json.dumps(record, indent=2) + '\n')
        return record


def metric(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return '—'

    def fmt(value):
        return str(value) if isinstance(value, int) else f'{value:.4f}'.rstrip('0').rstrip('.')

    if len(values) == 1:
        return fmt(values[0])
    return f'{fmt(statistics.median(values))} [{fmt(min(values))}–{fmt(max(values))}]'


def accuracy(rows):
    scored = [r for r in rows if r['outcome'] == 'completed']
    values = []
    for key in ('precision', 'recall', 'none'):
        scores = [r[key] for r in scored if key in r]
        values.append(f'{statistics.mean(scores):.1%}' if scores else '—')
    return '/'.join(values)


def comparisons(records):
    # A runs on fewer tasks. Match task and folder before comparing conditions.
    cells = {}
    for trial, record in records.items():
        cells.setdefault((trial.task, trial.size), {}).setdefault(trial.condition, []).append(record)
    lines = ['| Tasks | Pair | Matched cells | Token ratio | Left P/R/none | Right P/R/none |',
             '|---|---|---:|---:|---|---|']
    for label, tasks in [('All', TASKS), ('Candidate-heavy', HEAVY), ('Albums', ALBUMS)]:
        for left, right in ('AB', 'AC', 'BC'):
            pairs = [groups for (task, size), groups in cells.items()
                     if task in tasks and left in groups and right in groups]
            if not pairs:
                continue
            totals = []
            scores = []
            for condition in (left, right):
                rows = [r for pair in pairs for r in pair[condition]]
                scores.append(f'{accuracy(rows)} ({sum(r["outcome"] == "completed" for r in rows)}/{len(rows)})')
                if all(r['total'] for r in rows):
                    totals.append(sum(statistics.median(r['total'] for r in pair[condition]) for pair in pairs))
            ratio = f'{totals[0] / totals[1]:.2f}×' if len(totals) == 2 else '—'
            lines.append(f'| {label} | {left}/{right} | {len(pairs)} | {ratio} | {scores[0]} | {scores[1]} |')
    return lines


def summary(records, metadata):
    lines = [metadata, '', 'Wall time excludes indexing. Each trial is a single observation. '
             'For repeated cells the table shows medians [min–max]. '
             'Overall rows sum the observations and average applicable valid scores. '
             'The last column counts valid answers.', '']
    for condition, note in NOTES.items():
        lines.append(f'- {condition} — `{note}`')
    if len({trial.condition for trial in records}) > 1:
        lines += ['', 'Ratios divide sums of per-cell median totals on shared tasks and folder sizes. '
                  'Tokens include failed attempts. Scores average valid answers. '
                  'Parentheses give valid answers over attempts.', '', *comparisons(records)]
    lines += ['',
              '| Task | Photos | Condition | Total | Above | First input | Model calls | Image reads | VG calls | '
              'Wall s | Index s | P/R/none | Outcome | Valid |',
              '|' + '---|' * 14]
    keys = ('total', 'above', 'first_input', 'turns', 'reads', 'calls', 'wall_s', 'index_s')
    groups = {}
    for trial, row in records.items():
        groups.setdefault((trial.task, trial.size, trial.condition), []).append(row)
    for condition in NOTES:
        rows = [r for t, r in records.items() if t.condition == condition]
        if rows:
            groups['Overall', 'all', condition] = rows
    for (task, size, condition), rows in groups.items():
        valid = sum(r['outcome'] == 'completed' for r in rows)
        outcomes = ', '.join(sorted({r['outcome'] for r in rows}))
        if task == 'Overall':
            scores = accuracy(rows)
            sums = {key: sum(r[key] for r in rows) for key in keys
                    if key != 'first_input' and all(r.get(key) is not None for r in rows)}
            values = [sums]
        else:
            values = rows
            scored = [r for r in rows if r['outcome'] == 'completed']
            scores = '/'.join(metric(scored, key) for key in ('precision', 'recall', 'none'))
        cells = ' | '.join(metric(values, key) for key in keys)
        lines.append(f'| {task} | {size} | {condition} | {cells} | {scores} | {outcomes} | {valid}/{len(rows)} |')
    lines += ['', '| Trial | Model | Uncached input | Cache read | Cache write | Output | USD |',
              '|---|---|---:|---:|---:|---:|---:|']
    for trial, r in records.items():
        values = ' | '.join(metric([r], k) for k in (TOKENS[0], TOKENS[3], TOKENS[2], TOKENS[1], 'usd'))
        lines.append(f"| {trial} | {r['model']} | {values} |")
    return '\n'.join(lines) + '\n'


def run(trials, rows, cache, here, binary, sha, auth, args):
    args.model = args.model or MODELS[args.agent]
    phase_limit, single_limit = (12_000_000, 3_000_000) if args.agent == 'codex' else (3_000_000, 500_000)
    limit = min(args.token_limit or phase_limit, phase_limit)
    now = datetime.datetime.now(datetime.timezone.utc)
    raw = cache / 'runs' / f'agent-tokens-{now:%Y%m%dT%H%M%S%fZ}'
    raw.mkdir(parents=True, mode=0o700)
    report = here / 'results' / f'agent-tokens-{now.date()}.md'
    cli = subprocess.check_output([args.agent, '--version'], text=True).strip()
    version = subprocess.check_output([binary, '--version'], text=True).strip()
    mode = 'low reasoning' if args.agent == 'codex' else f'40 turns, ${BUDGET} cap'
    metadata = (f'## Agent tokens {now.isoformat()}\n\n{platform.platform()}, {os.cpu_count()} CPUs. '
                f'{cli}, requested {args.model}, {mode}, {auth}, timeout {args.timeout}s. '
                f'{version} at {sha}. Raw directory `{raw.name}`.')
    (raw / 'metadata.txt').write_text(metadata + '\n')
    records = {}
    spent = 0
    print(f'Raw records: {raw}', file=sys.stderr)
    for trial in trials:
        print(f'Running {trial}', file=sys.stderr, flush=True)
        record = trial_run(trial, rows, cache, binary, raw, args)
        records[trial] = record
        spent += record['total'] or 0
        print(f"{record['outcome']}, {record['total']} tokens, {spent} cumulative", file=sys.stderr)
        if spent > limit or (record['total'] or 0) > single_limit:
            print('Token limit exceeded, stopping.', file=sys.stderr)
            break
        if record['outcome'] in ('error', 'timeout'):
            break
    with report.open('a') as out:
        print(summary(records, metadata), file=out)
    print(report)
    if records[trial]['outcome'] in ('error', 'timeout'):
        raise RuntimeError(f'failed trial {trial}, inspect {raw}')
