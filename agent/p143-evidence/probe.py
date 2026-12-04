"""Rehearse verification of downloaded authoring material for a pinned candidate."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from agent import holdout_authoring as authoring
from agent.assemble_development import write_json
from agent.eval_freeze import FreezeError, hash_bytes


OLD_MANUAL_SHA = '96faf6d85afce884ac675e446d0bb03fa5c710df9daf6bb602aa15fd785cb366'


def run_cli(workdir, packet, *options):
    env = {**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONIOENCODING': 'utf-8'}
    return subprocess.run([sys.executable, '-m', 'agent.holdout_authoring', '--inspect', str(packet), *options],
                          cwd=workdir, env=env, capture_output=True, text=True, encoding='utf-8', timeout=20)


def reject_cli(workdir, packet, *options):
    attempted = run_cli(workdir, packet, *options)
    assert attempted.returncode == 2 and not attempted.stdout and attempted.stderr, attempted
    return attempted.stderr


def check_manifest_binding(packet, manifest, folder):
    config_error = "does not match the candidate's evaluation config, evidence snapshot or rubric"
    raw = packet.read_bytes()
    index, files, digest = authoring.inspect_packet(packet)
    assert raw == authoring.package(index, files['rubric.md'])

    def configuration_disagreement():
        old = REPO / 'agent/p141-evidence/evaluation-config.json'
        baseline = deepcopy(manifest)
        baseline['evaluation_config'] = {'path': old.relative_to(REPO).as_posix(), 'sha256': hash_bytes(old.read_bytes())}
        return packet, baseline

    def index_disagreement(field, override):
        revised = deepcopy(index)
        revised[field] = override
        return repack(field, revised, files['rubric.md'])

    def repack(name, revised, rubric):
        altered = folder / (name + '.zip')
        data = authoring.package(revised, rubric)
        altered.write_bytes(data)
        patched = deepcopy(manifest)
        patched['holdout_authoring']['sha256'] = hash_bytes(data)
        return altered, patched

    other_rubric = files['rubric.md'] + b'\nTest rubric addition.\n'
    changed_rubric, changed_rubric_manifest = repack('rubric', {**index, 'rubric_sha256': hash_bytes(other_rubric)}, other_rubric)
    other_snapshot = '0' * 64
    assert other_snapshot != index['source_snapshot']
    controls = {
        'older_evaluation_configuration': configuration_disagreement(),
        'repacked_source_snapshot': index_disagreement('source_snapshot', other_snapshot),
        'repacked_scoring_rubric': (changed_rubric, changed_rubric_manifest),
    }
    rejected = []
    for name, (alternate, altered_manifest) in controls.items():
        authoring.inspect_packet(alternate, expected_sha256=altered_manifest['holdout_authoring']['sha256'])
        manifest_path = folder / (name + '.json')
        write_json(manifest_path, altered_manifest)
        with patch.object(authoring, 'MANIFEST', manifest_path):
            try:
                authoring.inspect_published_packet(alternate)
            except FreezeError as exc:
                assert config_error in str(exc), (name, exc)
            else:
                raise AssertionError(f'{name} was accepted against the published release')
        rejected.append(name)
    return rejected


def exercise(packet, folder):
    manifest = json.loads(authoring.MANIFEST.read_bytes())
    bundled = REPO / manifest['holdout_authoring']['path']
    download = folder / 'downloaded.zip'
    shutil.copyfile(packet, download)
    assert download.read_bytes() == bundled.read_bytes()
    accepted = run_cli(folder, download, '--published')
    assert accepted.returncode == 0, accepted.stderr
    report = json.loads(accepted.stdout)
    index, _, _ = authoring.inspect_packet(download)
    assert report == {'runs': len(index['runs']), 'groups': len(index['groups']), 'documents': len(index['documents']),
                      'binding': 'release_manifest', 'archive_sha256': manifest['holdout_authoring']['sha256'],
                      'configuration_sha256': manifest['evaluation_config']['sha256']}
    assert 'separately supplied SHA-256' in reject_cli(folder, download, '--sha256', OLD_MANUAL_SHA)
    assert 'in place of --sha256' in reject_cli(folder, download, '--published', '--sha256', report['archive_sha256'])
    other_release = REPO / 'agent/p141-evidence/holdout-authoring.zip'
    assert run_cli(folder, other_release).returncode == 0
    assert 'separately supplied SHA-256' in reject_cli(folder, other_release, '--published')
    damaged = folder / 'partial.zip'
    damaged.write_bytes(download.read_bytes()[:-31])
    assert 'separately supplied SHA-256' in reject_cli(folder, damaged, '--published')
    with (patch('socket.socket', side_effect=AssertionError('Network disabled during offline inspection')),
          patch('subprocess.Popen', side_effect=AssertionError('Subprocesses disabled during offline inspection'))):
        assert authoring.inspect_published_packet(download)[2] == report['archive_sha256']
        controls = check_manifest_binding(download, manifest, folder)
    return {'published_packet_verified': True, 'legacy_manual_hash_reproduced': True,
            'previous_packet_accepted_for_historical_inspection': True,
            'published_download_rejected': ['previous_release', 'truncated_archive'],
            'inconsistent_metadata_rejected': controls, 'offline_inspection_verified': True,
            'new_independent_cases': 0, 'new_human_ratings': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='profiler-authoring-handoff-') as folder:
        result = exercise(args.packet.resolve(strict=True), Path(folder))
    write_json(args.output, result)


if __name__ == '__main__':
    main()
