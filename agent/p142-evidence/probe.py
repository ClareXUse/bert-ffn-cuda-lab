"""Rehearse independent document version checks over HTTP and from a portable journal."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.eval_freeze import hash_bytes
from agent.evaluation_snapshot import encode
from agent.model_outage_probe import service
from agent.observability import replay
from agent.runtime import ToolTransport, run
from agent.runtime_tools import TOOLS, failure
from agent.task_evidence import export, verify_bytes
from agent.trace_documents import document_version_check


def settings():
    questions = json.loads((HERE / 'questions.json').read_bytes())
    return {row['id']: {key: value for key, value in row.items() if key != 'id'} for row in questions}


def control_cases(common):
    first = common['activity-pair']
    strict = {**first, 'question': first['question'] + ' Only answer if both versions are verified.'}
    three = {'question': 'Compare the PyTorch 2.4, 2.5 and 2.6 official documentation for record_shapes.',
             'required_sources': ['official_docs']}
    return {
        'conflict': {**first, 'docs_version': '2.7'},
        'corrected': first,
        'strict': strict,
        'all-absent': three,
        'budget': {**three, 'budget': {'max_tools': 2}},
    }


def verify_edits(saved, root):
    def altered_version(result):
        result['answer']['document_coverage']['versions'][0]['version'] = '9.9'

    def wrong_term(result):
        result['answer']['document_coverage']['versions'][0]['status'] = 'verified'

    def wrong_receipt(result):
        result['answer']['document_coverage']['versions'][0]['trace_index'] = False

    def dropped_fields(result):
        result['answer'].pop('document_coverage')
        result['trace'].pop()

    def wrong_scope(result):
        result['trace'][0]['effective_arguments'] = {**result['trace'][0]['arguments'], 'version': '9.9'}

    for edit in (altered_version, wrong_term, wrong_receipt, dropped_fields, wrong_scope):
        payload = deepcopy(saved)
        edit(payload['task']['result'])
        envelope = {'format': 'profiler-task-evidence/1', 'payload': payload,
                    'payload_sha256': hash_bytes(encode(payload))}
        try:
            verify_bytes(encode(envelope) + b'\n', root=root)
        except ValueError:
            continue
        raise AssertionError(f'Invalid coverage survived {edit.__name__}')
    return 5


def follow(client, directory, root, token, port, name, spec):
    spec_path, journal = directory / f'{name}.json', directory / f'{name}.sqlite'
    write_json(spec_path, spec)
    invocation = [sys.executable, '-m', 'agent.task_client', '--spec', str(spec_path), '--journal', str(journal),
                  '--port', str(port)]
    child = subprocess.run(invocation, cwd=REPO, timeout=38, capture_output=True,
                           env={**os.environ, 'PROFILER_SESSION_TOKEN': token, 'PYTHONIOENCODING': 'utf-8'})
    assert child.returncode == (4 if name == 'budget' else 0), (name, child.returncode, child.stderr.decode(errors='replace'))
    task = json.loads(child.stdout)['task']
    assert client.get(f"/v1/tasks/{task['task_id']}").raise_for_status().json() == task
    bundle = directory / f'{name}-portable.json'
    exported = export(journal, bundle)
    saved, audit = verify_bytes(bundle.read_bytes(), expected_sha256=exported['sha256'], root=root)
    result = task['result']
    answer = result['answer']
    assert saved['task'] == task and saved['events'][-1]['kind'] == 'finished'
    assert result['tokens'] == {'input': 0, 'output': 0}
    assert not any(row['event'] in {'model', 'model_error'} for row in result['trace'])
    assert audit['registered_replay']['matched_tool_receipts'] == result['tool_calls']
    record = {'status': task['status'], 'reason': result['stop_reason'], 'tools': result['tool_calls'],
              'coverage': answer.get('document_coverage'), 'claims': [row['claim']['version'] for row in answer['claims']],
              'cli_exit': child.returncode, 'clarification': answer.get('clarification')}
    if name == 'corrected':
        record['mutations_rejected'] = verify_edits(saved, root)
    if name == 'budget':
        record['budget'] = audit['budget_receipt']
    return task['task_id'], record


def exercise_http(root, cases):
    with TemporaryDirectory(prefix='profiler-document-versions-') as tmp, socket.socket() as unavailable:
        directory = Path(tmp)
        unavailable.bind(('127.0.0.1', 0))
        upstream = unavailable.getsockname()[1]
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=12, trust_env=False) as client, service(
            REPO, directory, client, port, None, upstream, root, root / 'evidence.sqlite', root / 'corpus.sqlite',
            options=('--model-port', str(upstream), '--separate-evidence-worker'),
        ):
            token = client.post('/v1/sessions').raise_for_status().json()['token']
            client.headers['Authorization'] = 'Bearer ' + token
            replies = {key: follow(client, directory, root, token, port, key, spec) for key, spec in cases.items()}
            assert len({task_id for task_id, _ in replies.values()}) == len(cases)
    reports = {key: value for key, (_, value) in replies.items()}
    assert [(item['version'], item['status']) for item in reports['corrected']['coverage']['versions']] == [
        ('2.5', 'source_version_missing'), ('2.7', 'verified')]
    assert [(reports[name]['status'], reports[name]['tools'], reports[name]['claims']) for name in cases] == [
        ('insufficient_evidence', 0, []), ('partial_answer', 2, ['2.7']), ('insufficient_evidence', 2, []),
        ('insufficient_evidence', 3, []), ('failed', 0, []),
    ]
    assert reports['conflict']['clarification']['kind'] == 'document_version'
    assert reports['budget']['budget'] == {'limit': 2, 'used': 0, 'required_calls': 3}
    return reports


class NoModel:
    def chat(self, *args, **kwargs):
        raise AssertionError('Bound document lookups tried to contact the model')


class Interrupted(Exception):
    """Simulate the process stopping after one saved receipt."""


def exercise_recovery(root, spec):
    class Checkpoint:
        def __init__(self):
            self.resume_state = None
            self.elapsed_before = 0
            self.started_utc = datetime.now(timezone.utc).isoformat()
            self.interrupt = True

        def cancel_requested(self):
            return False

        def save(self, state, elapsed):
            self.resume_state, self.elapsed_before = deepcopy(state), elapsed
            if self.interrupt and state['tool_calls'] == 1:
                raise Interrupted

    checkpoint = Checkpoint()
    transport = ToolTransport(root, root / 'evidence.sqlite', root / 'corpus.sqlite')
    options = dict(adapter=NoModel(), transport=transport, durability=checkpoint,
                   bind_trace_docs=True, verify_claims=True, **spec)
    try:
        run(**options)
    except Interrupted:
        saved = deepcopy(checkpoint.resume_state['trace'])
    else:
        raise AssertionError('The checkpoint test never interrupted the task')
    checkpoint.interrupt = False
    result = run(**options)
    checked = replay(result, require_references=True)
    assert result['trace'][:1] == saved and checked['metrics']['tool_calls'] == 2
    assert checked['outcome']['status'] == 'partial_answer' and checked['metrics']['model_calls'] == 0
    return {'saved_receipts': len(saved), 'total_receipts': checked['metrics']['tool_calls'],
            'status': checked['outcome']['status']}


def exercise_operational(root, spec):
    transport = ToolTransport(root, root / 'evidence.sqlite', root / 'corpus.sqlite')

    class SlowFirstVersion:
        def invoke(self, name, arguments, timeout):
            return (failure('tool_timeout', 'Injected exact-version search timeout')
                    if arguments['version'] == '2.5' else transport.invoke(name, arguments, timeout))

    result = run(adapter=NoModel(), transport=SlowFirstVersion(), bind_trace_docs=True, verify_claims=True, **spec)
    checked = replay(result, require_references=True)
    assert checked['outcome']['stop_reason'] == 'tool_timeout' and checked['metrics']['tool_calls'] == 2
    assert result['answer']['tool_failure'] == {'code': 'tool_timeout', 'tool': 'search_docs', 'trace_index': 0}
    assert not result['answer']['claims'] and not result['answer'].get('document_coverage')
    return {'reason': result['stop_reason'], 'tools': result['tool_calls']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    specs = settings()
    cases = control_cases(specs)
    root = args.root.resolve(strict=True)
    question = cases['corrected']['question']
    assert document_version_check(question, None, [], set(TOOLS))
    assert not document_version_check(question + ' Also read the registered experiment.', None, [], set(TOOLS))
    assert not document_version_check(question, None, ['code', 'official_docs'], set(TOOLS))
    assert not document_version_check(question + ' Use the exact query given.', None, [], set(TOOLS))
    write_json(args.output, {'cases': exercise_http(root, cases),
                             'operational': exercise_operational(root, cases['corrected']),
                             'checkpoint_recovery': exercise_recovery(root, cases['corrected']), 'new_gpu_samples': 0})


if __name__ == '__main__':
    main()
