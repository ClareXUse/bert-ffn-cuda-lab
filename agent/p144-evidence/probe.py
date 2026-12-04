"""Compare the frozen evaluation corpus with the versioned Profiler profile."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.assemble_development import write_json
from agent.claim_verification import official_facts
from agent.corpus import passages, profiler_26_registration
from agent.demo import make_request
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import ToolTransport, run
from agent.tasks import source_snapshot


QUERIES = {
    'activities': 'Which activity values in ProfilerActivity request CPU and CUDA kernel activity?',
    'export': 'What does export_chrome_trace output when Kineto is enabled?',
    'overhead': 'What additional overhead can record_shapes incur?',
    'schedule': 'What does skip_first_wait change in torch.profiler.schedule?',
}
EXPECTED = {
    'activities': 'profiler_activity_selection',
    'export': 'profiler_export_trace',
    'overhead': 'profiler_record_shapes_overhead',
    'schedule': 'profiler_schedule_steps',
}
SOURCES = ['official_docs']


class NoModel:
    def chat(self, *args, **kwargs):
        raise AssertionError('The exact evidence check attempted model generation')


def spec(question, versions='2.6 and 2.7', **fields):
    return {'question': f'According to the PyTorch {versions} official documentation, give the result in each version. {question}',
            'required_sources': SOURCES, **fields}


def summarize(result, registry):
    verified = replay(result, require_references=True)
    audit_answer(result)
    tools = [row for row in result['trace'] if row['event'] == 'tool']
    assert registry.audit(tools)['matched_tool_receipts'] == len(tools)
    answer = result['answer']
    return {'status': answer['status'], 'coverage': answer['document_coverage'],
            'sources': [row['url'] for row in answer['references']],
            'claims': [{key: row['claim'][key] for key in ('version', 'fact')} for row in answer['claims']],
            'model_calls': verified['metrics']['model_calls'], 'tools': len(tools)}


def exercise(root, specs):
    transport = ToolTransport(root, root / 'evidence.sqlite', root / 'corpus.sqlite')
    registry = RegisteredReceiptReplay(root)
    reports = {}
    for name, fields in specs.items():
        result = run(adapter=NoModel(), transport=transport, bind_trace_docs=True, verify_claims=True, **fields)
        report = summarize(result, registry)
        assert report['model_calls'] == 0
        reports[name] = report
        if name == 'activities' and report['status'] == 'answered':
            altered = deepcopy(result)
            altered['answer']['document_coverage']['versions'][0]['trace_index'] = 1
            try:
                replay(altered, require_references=True)
            except ReplayError:
                pass
            else:
                raise AssertionError('Replay accepted a proof from the wrong version lookup')
            altered = deepcopy(result)
            altered['answer']['claims'][0]['claim']['version'] = '2.7'
            try:
                replay(altered, require_references=True)
            except ReplayError:
                pass
            else:
                raise AssertionError('Replay accepted a version-mislabeled claim')
    return reports


def ready_release_snapshot(root):
    return source_snapshot(root, root / 'evidence.sqlite', root / 'corpus.sqlite', portable=True)


def check_broad_retrieval(base, expanded):
    transports = [ToolTransport(root, root / 'evidence.sqlite', root / 'corpus.sqlite') for root in (base, expanded)]
    for query in ('ProfilerActivity activities CPU CUDA', 'export_chrome_trace path Kineto profiler trace export',
                  'record_shapes additional overhead', 'torch.profiler.schedule skip_first_wait', 'cudaGraphLaunch'):
        for source_kind in (None, 'official_docs'):
            arguments = {'query': query, 'limit': 3}
            if source_kind:
                arguments['kind'] = source_kind
            first, second = (transport.invoke('search_docs', arguments, 10) for transport in transports)
            assert first.model_dump(mode='json') == second.model_dump(mode='json') and first.status == 'ok'
            assert all(item['version'] != '2.6' for item in second.data)
    return 10


def exercise_http(root, settings, reports):
    registry = RegisteredReceiptReplay(root)
    with TemporaryDirectory(prefix='profiler-release-docs-') as tmp, socket.socket() as unused:
        unused.bind(('127.0.0.1', 0))
        unavailable = unused.getsockname()[1]
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=12, trust_env=False) as client, service(
                REPO, Path(tmp), client, port, None, unavailable, root, root / 'evidence.sqlite', root / 'corpus.sqlite',
                options=('--model-port', str(unavailable), '--separate-evidence-worker')):
            token = client.post('/v1/sessions').raise_for_status().json()['token']
            client.headers['Authorization'] = 'Bearer ' + token
            cases = ('activities', 'overhead', 'single', 'three-releases', 'require-all')
            for name in cases:
                _, result, events = make_request(client, name, settings[name])
                assert summarize(result, registry) == reports[name]
                assert [event['detail']['attempt'] for event in events if event['kind'] == 'tool'] == list(range(1, result['tool_calls'] + 1))
                assert events[-1]['kind'] == 'finished' and events[-1]['detail']['status'] == result['answer']['status']
    return len(cases)


def verify_source(root):
    manifest = profiler_26_registration()
    article = manifest['article']
    chunks = {row['id']: row for row in passages(root / 'corpus.sqlite', article['version'], 'official_docs')}
    assert len(chunks) == 39
    observed = json.loads((root / 'prepare-summary.json').read_bytes())
    registered = next(row for row in observed['verified_articles'] if row['version'] == article['version'])
    assert {key:registered[key] for key in article} == article
    assert observed['verified_claim_paragraphs'] == 18
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'expanded', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    base, expanded = (path.resolve(strict=True) for path in (args.base, args.expanded))
    before, after = (ready_release_snapshot(path) for path in (base, expanded))
    assert before != after
    versions = '2.5, 2.6 and 2.7'
    specs = {name: spec(question) for name, question in QUERIES.items()}
    specs.update({'single': spec(QUERIES['activities'], versions='2.6', docs_version='2.6'),
                  'three-releases': spec(QUERIES['activities'], versions=versions),
                  'require-all': spec(QUERIES['activities'] + ' Only answer if all versions are verified.', versions=versions)})
    original = exercise(base, {name: fields for name, fields in specs.items() if name in QUERIES})
    current = exercise(expanded, specs)
    for name, fact in EXPECTED.items():
        assert original[name]['status'] == 'partial_answer' and len(original[name]['claims']) == 1
        assert current[name]['status'] == 'answered' and current[name]['claims'] == [
            {'version': release, 'fact': fact} for release in ('2.6', '2.7')]
        assert len(set(current[name]['sources'])) == 2 and current[name]['tools'] == 2
    assert current['single']['status'] == 'answered' and current['single']['tools'] == 1
    assert current['three-releases']['status'] == 'partial_answer'
    assert current['three-releases']['coverage']['versions'][0]['status'] == 'source_version_missing'
    assert current['require-all']['status'] == 'insufficient_evidence' and not current['require-all']['claims']
    assert len(official_facts('2.6')) == len(QUERIES)
    report = {'inputs': {'baseline_snapshot': before, 'comparison_snapshot': after},
              'base': original, 'expanded': current, 'unscoped_equal': check_broad_retrieval(base, expanded),
              'http_sse_checks': exercise_http(expanded, specs, current), 'new_article_chunks': verify_source(expanded),
              'mutations_rejected': 2, 'new_gpu_samples': 0, 'new_independent_cases': 0}
    write_json(args.output, report)


if __name__ == '__main__':
    main()
