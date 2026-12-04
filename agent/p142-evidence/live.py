import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def run_suite(args):
    from agent.assemble_development import write_json
    from agent.eval_freeze import Case
    from agent.evaluate_answers import RELEASE_AGENT, model_and_config, run_case
    from agent.observability import replay
    from agent.registered_receipts import RegisteredReceiptReplay
    from agent.release_evaluation import audit_answer
    from agent.release_preflight import verify_implementation, verify_snapshot
    from agent.runtime import ToolTransport

    root = args.root.resolve(strict=True)
    db, corpus = root / 'evidence.sqlite', root / 'corpus.sqlite'
    questions = json.loads((HERE / 'questions.json').read_bytes())
    registered = RegisteredReceiptReplay(root)
    if args.replay:
        with ZipFile(args.replay) as archive:
            assert archive.namelist() == ['run.json']
            sealed = json.loads(archive.read('run.json'))
        config, results = sealed['configuration'], sealed['results']
        expected = json.loads(args.configuration.read_bytes())
        assert config == expected | {'arms': [RELEASE_AGENT]}
        verify_implementation(expected)
        verify_snapshot(root, expected)
    else:
        model, config = model_and_config(root, db, corpus, [RELEASE_AGENT])
        transport = ToolTransport(root, db, corpus)
        results = {row['id']: run_case(Case(**row, leakage_groups=['template:document-version-followup', 'document:pytorch']),
                                       RELEASE_AGENT, model, transport, None) for row in questions}
        assert model.describe() == config['model']
    report = {}
    for row in questions:
        result = results[row['id']]
        assert row['question'] == result['question'] and row.get('docs_version') == result['document_version']
        audit_answer(result)
        view = replay(result, require_references=True)
        receipts = [event for event in result['trace'] if event['event'] == 'tool']
        answer = result['answer']
        report[row['id']] = {
            'status': answer['status'], 'reason': result['stop_reason'],
            'versions_in_answer': sorted({item['claim']['version'] for item in answer['claims']
                                          if item['claim']['kind'] == 'documentation'}),
            'document_coverage': answer.get('document_coverage'),
            'calls': [{'version': event.get('effective_arguments', event['arguments']).get('version'),
                       'code': (event['result']['error'] or {}).get('code', 'ok')}
                      for event in receipts if event['name'] == 'search_docs'],
            'model_calls': view['metrics']['model_calls'],
            'verified_tool_receipts': registered.audit(receipts)['matched_tool_receipts'],
        }
        print(row['id'], report[row['id']]['status'], report[row['id']]['versions_in_answer'], flush=True)
    if args.replay:
        assert report == sealed['report']
        write_json(args.output, report)
    else:
        write_json(args.output, {'configuration':config, 'results':results, 'report':report})


def main():
    parser = argparse.ArgumentParser(description='Compare explicit document release follow-up behavior.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--checkout', type=Path, default=REPO)
    parser.add_argument('--configuration', type=Path, default=HERE / 'evaluation-config.json')
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))
    run_suite(args)


if __name__ == '__main__':
    main()
