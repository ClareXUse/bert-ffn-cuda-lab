"""Archive repository license evidence at the earliest candidate's creation time."""
import argparse
import base64
from collections import defaultdict
from pathlib import Path
from .collect_pilot import Fetcher
from .data_audit import read_jsonl, write_json, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    f = Fetcher(a.out)
    groups = defaultdict(list)
    for row in read_jsonl(a.snapshots):
        if row.get('created_at') and '#' in row['id']:
            groups[row['id'].split('#')[0]].append(row)
    result = []
    for repo, rows in sorted(groups.items()):
        key = repo.replace('/', '__')
        license_obj, current_ref = f.get(f'https://api.github.com/repos/{repo}/license', key + '-license')
        earliest = min(r['created_at'] for r in rows)
        latest = max(r['created_at'] for r in rows)
        commits, commit_ref = f.get(f'https://api.github.com/repos/{repo}/commits', key + '-historical-commit',
                                    {'until': earliest, 'per_page': 1})
        if not commits:
            raise ValueError('No historical commit: ' + repo)
        sha = commits[0]['sha']
        old, old_ref = f.get(f'https://api.github.com/repos/{repo}/contents/' + license_obj['path'], key + '-historical-license', {'ref': sha})
        content = base64.b64decode(old['content'])
        (a.out / (key + '-historical-LICENSE.txt')).write_bytes(content)
        changes, change_ref = f.get(f'https://api.github.com/repos/{repo}/commits', key + '-license-changes',
                                    {'path':license_obj['path'], 'since':earliest, 'until':latest, 'per_page':100})
        if len(changes) >= 100:
            raise ValueError('License history pagination required')
        historical_spdx = 'Apache-2.0' if b'Apache License' in content and b'Version 2.0, January 2004' in content else 'MIT' if b'Permission is hereby granted, free of charge' in content else 'UNREVIEWED'
        change_licenses = []
        for change in changes:
            changed, receipt = f.get(f'https://api.github.com/repos/{repo}/contents/' + license_obj['path'],
                                     key + '-license-at-' + change['sha'], {'ref':change['sha']})
            changed_content = base64.b64decode(changed['content'])
            changed_spdx = 'Apache-2.0' if b'Apache License' in changed_content and b'Version 2.0, January 2004' in changed_content else 'MIT' if b'Permission is hereby granted, free of charge' in changed_content else 'UNREVIEWED'
            (a.out / (key + '-LICENSE-' + change['sha'] + '.txt')).write_bytes(changed_content)
            change_licenses.append(dict(commit=change['sha'], date=change['commit']['committer']['date'],
                                        spdx=changed_spdx, sha256=digest(changed_content), receipt=receipt))
        result.append(dict(repo=repo, earliest_candidate=earliest, commit=sha,
                           latest_candidate=latest, current_license_spdx=license_obj['license']['spdx_id'],
                           historical_license_spdx=historical_spdx, historical_license_sha256=digest(content),
                           intervening_license_commits=[c['sha'] for c in changes], change_licenses=change_licenses, change_receipt=change_ref,
                           current_receipt=current_ref, historical_receipt=old_ref, commit_receipt=commit_ref,
                           terms_url='https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license',
                           basis='GitHub Terms D.6 contribution under repository license; research use only; preserve attribution; no raw-text redistribution',
                           scope='Issue body contribution; classification table separately MIT; comments for review only',
                           limitations='Not a legal opinion; separate contributor agreements may supersede terms; model adapter not redistributed'))
        print(repo, sha, license_obj['license']['spdx_id'], flush=True)
    write_json(a.out / 'source_rights.json', result)


if __name__ == '__main__':
    main()
