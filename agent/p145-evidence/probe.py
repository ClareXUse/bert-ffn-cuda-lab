"""Reproduce the registered RTX 3090 Windows capture diagnosis with pinned build evidence."""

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
from agent.claim_verification import WINDOWS_PROFILE_RUN
from agent.corpus import passages, profiler_251_registration
from agent.demo import make_request
from agent.model_outage_probe import service
from agent.observability import ReplayError, replay
from agent.profile_capture_diagnosis import profile_diagnosis
from agent.registered_receipts import RegisteredReceiptReplay
from agent.release_evaluation import audit_answer
from agent.runtime import ToolTransport, run
from agent.runtime_tools import TOOLS


CASE = {'question': f'For registered trace {WINDOWS_PROFILE_RUN}, explain why CUDA kernel events were missing. '
                    'Check the PyTorch 2.5.1 Windows MSVC Kineto CUPTI configuration.',
        'required_sources': ['experiment', 'official_docs'], 'docs_version': '2.5.1'}
LOCAL = {'question': '解释已登记的 RTX 3090 Windows Profiler 采集为何没有 CUDA 事件，结合 PyTorch 2.5.1 的 Kineto 构建配置。',
         'required_sources': ['experiment', 'official_docs'], 'cohort': WINDOWS_PROFILE_RUN.split('/')[0]}
SCHEDULE = {'question': 'According to PyTorch 2.5.1, 2.6 and 2.7 official documentation, '
                        'what does skip_first_wait change in torch.profiler.schedule in each version?',
            'required_sources': ['official_docs']}
API = {
    'export': 'According to the PyTorch 2.5.1 official docs, what does export_chrome_trace output?',
    'activity': 'According to the PyTorch 2.5.1 official docs, which ProfilerActivity flags select CPU and CUDA kernel activity?',
    'shape': 'According to the PyTorch 2.5.1 official docs, what additional overhead does record_shapes incur?',
}


class NoModel:
    def chat(self, *args, **kwargs):
        raise AssertionError('Version-specific evidence checks attempted model generation')


def verified(result, registry):
    audit_answer(result)
    observation = replay(result, require_references=True)
    calls = [row for row in result['trace'] if row['event'] == 'tool']
    assert registry.audit(calls)['matched_tool_receipts'] == len(calls)
    assert observation['metrics']['model_calls'] == 0
    answer = result['answer']
    return {'status':answer['status'], 'tools':len(calls), 'sources':[row['url'] for row in answer['references']],
            'diagnosis':answer.get('profile_diagnosis'), 'coverage':answer.get('document_coverage'),
            'claims':[{'kind':row['claim']['kind'], 'text':row['text'],
                       'capture':row.get('capture'), 'version':row['claim'].get('version')} for row in answer['claims']]}


def compare(root, cases):
    registry = RegisteredReceiptReplay(root)
    transport = ToolTransport(root, root / 'evidence.sqlite', root / 'corpus.sqlite')
    results, reports = {}, {}
    for name, spec in cases.items():
        result = run(adapter=NoModel(), transport=transport, verify_claims=True, bind_trace_docs=True, **spec)
        reports[name] = verified(result, registry)
        results[name] = result
    return results, reports


def check_altered(result):
    changed_number, changed_build, changed_scope, omitted = (deepcopy(result) for _ in range(4))
    changed_number['answer']['claims'][0]['capture']['cpu_op_events'] = 77
    changed_build['answer']['profile_diagnosis']['build_verified'] = False
    changed_scope['trace'][1]['effective_arguments'] = {**changed_scope['trace'][1]['arguments'], 'version':'2.7'}
    omitted['answer'].pop('profile_diagnosis')
    omitted['trace'].pop()
    for payload in (changed_number, changed_build, changed_scope, omitted):
        try:
            replay(payload, require_references=True)
        except ReplayError:
            continue
        raise AssertionError('Replay accepted a mutated profiler diagnosis')
    return 4


def check_http(root, cases, reports):
    catalog = RegisteredReceiptReplay(root)
    with TemporaryDirectory(prefix='profiler-251-evidence-', ignore_cleanup_errors=True) as local, socket.socket() as backend:
        backend.bind(('127.0.0.1', 0))
        model_port = backend.getsockname()[1]
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=12, trust_env=False) as client, service(
                REPO, Path(local), client, port, None, model_port, root, root / 'evidence.sqlite', root / 'corpus.sqlite',
                options=('--model-port', str(model_port), '--separate-evidence-worker')):
            token = client.post('/v1/sessions').raise_for_status().json()['token']
            client.headers['Authorization'] = 'Bearer ' + token
            for name, spec in cases.items():
                _, result, events = make_request(client, name, spec)
                assert verified(result, catalog) == reports[name]
                assert events[-1]['kind'] == 'finished' and events[-1]['detail']['status'] == result['answer']['status']
                assert [row['detail']['attempt'] for row in events if row['kind'] == 'tool'] == list(range(1, result['tool_calls'] + 1))
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','expanded','output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    base, root = (value.resolve(strict=True) for value in (args.base,args.expanded))
    cases={'diagnosis':CASE, 'localized-diagnosis':LOCAL, 'schedule':SCHEDULE}
    controls = {key:{'question':question, 'required_sources':['official_docs'], 'docs_version':'2.5.1'}
                for key,question in API.items()}
    _, original = compare(base, {'diagnosis':CASE})
    traces, current = compare(root, cases | controls)
    assert original['diagnosis']['status'] == 'partial_answer' and not original['diagnosis']['diagnosis']['build_verified']
    for name in ('diagnosis', 'localized-diagnosis'):
        answer = current[name]
        assert answer['status'] == 'answered' and answer['diagnosis']['build_verified'] and answer['tools'] == 2
        assert answer['claims'][0]['capture'] == {'status':'failed','cuda_kernel_events':0,'cpu_op_events':78}
        assert answer['claims'][1]['version'] == '2.5.1' and answer['sources'][-1].endswith('Dependencies.cmake#L1548-L1554')
    assert all(current[name]['status'] == 'answered' and current[name]['tools'] == 1 for name in controls)
    schedule = current['schedule']
    assert schedule['status'] == 'answered' and [row['version'] for row in schedule['claims']] == ['2.5.1','2.6','2.7']
    assert '签名中没有 skip_first_wait' in schedule['claims'][0]['text']
    assert all('skip_first_wait 只跳过第一次循环' in row['text'] for row in schedule['claims'][1:])
    question = CASE['question']
    assert not profile_diagnosis(question, None, '2.7', CASE['required_sources'], set(TOOLS))
    assert not profile_diagnosis(question, '3090-wsl-20261201-01', '2.5.1', CASE['required_sources'], set(TOOLS))
    assert not profile_diagnosis(question, None, '2.5.1', ['experiment'], set(TOOLS))
    sources = profiler_251_registration()
    chunks = list(passages(root / 'corpus.sqlite', '2.5.1', 'official_docs'))
    assert len(chunks) == len(sources['facts']) == 5
    write_json(args.output, {'baseline':original, 'candidate':current, 'http_sse':check_http(root, cases, current),
                             'corrected_scope_rejections':3, 'replay_mutations_rejected':check_altered(traces['diagnosis']),
                             'upstream_commit':sources['commit'],'new_gpu_samples':0, 'new_independent_cases':0})


if __name__ == '__main__':
    main()
