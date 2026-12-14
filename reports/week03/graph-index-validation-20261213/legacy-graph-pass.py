"""Standalone Add(x,b)->Relu rewrite with observable-value protection."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path


def validate(graph):
    if not isinstance(graph, dict) or not isinstance(graph.get('id'), str):
        raise ValueError('graph id must be a string')
    known = {'x', 'b'}
    for node in graph['nodes']:
        if not isinstance(node, list) or len(node) < 3:
            raise ValueError('invalid node')
        name, op, *args = node
        if name in known or op not in {'Add', 'Relu', 'BiasRelu'}:
            raise ValueError('duplicate output or unsupported operation')
        if len(args) != (1 if op == 'Relu' else 2) or any(a not in known for a in args):
            raise ValueError('invalid arity or non-topological input')
        known.add(name)
    if not graph['outputs'] or any(o not in known for o in graph['outputs']):
        raise ValueError('unknown visible output')


def rewrite(graph):
    validate(graph)
    result = copy.deepcopy(graph)
    uses = Counter(a for n in graph['nodes'] for a in n[2:])
    remove, replace, decisions = set(), {}, []
    for node in graph['nodes']:
        if node[1] != 'Add':
            continue
        name = node[0]
        consumers = [n for n in graph['nodes'] if name in n[2:]]
        reason = None
        if node[2:] != ['x', 'b']:
            reason = 'not_Add_x_b'
        elif name in graph['outputs']:
            reason = 'intermediate_visible'
        elif uses[name] != 1:
            reason = 'consumer_count_not_one'
        elif not consumers or consumers[0][1:] != ['Relu', name]:
            reason = 'sole_consumer_not_Relu'
        else:
            consumer = consumers[0]
            remove.add(name)
            replace[consumer[0]] = [consumer[0], 'BiasRelu', 'x', 'b']
        decisions.append({'add': name, 'reason': reason or 'fused'})
    result['nodes'] = [replace.get(n[0], n) for n in graph['nodes'] if n[0] not in remove]
    validate(result)
    return result, {'id': graph['id'], 'fusions': len(remove), 'decisions': decisions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    graphs = json.loads(args.input.read_text(encoding='utf-8-sig'))
    if len({g['id'] for g in graphs}) != len(graphs):
        raise ValueError('duplicate graph id')
    converted, audits = [], []
    for graph in graphs:
        changed, audit = rewrite(graph)
        again, second = rewrite(changed)
        if again != changed or second['fusions'] != 0:
            raise ValueError('pass is not idempotent')
        audit['second_pass_fusions'] = second['fusions']
        audit['idempotent'] = True
        converted.append(changed)
        audits.append(audit)
    args.output.write_text(json.dumps(converted, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    args.audit.write_text(json.dumps(audits, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(audits, ensure_ascii=False))


if __name__ == '__main__':
    main()
