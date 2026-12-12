import copy
import json
from pathlib import Path
import tempfile
import unittest
from fault_diagnosis.audit_triage import verify_snapshot, verify_history
from fault_diagnosis.data_audit import digest


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.row=dict(id='a/b#1',body='original',download_status='downloaded',
                      comments=[dict(body='actual comment')],target_text='actual comment')

    def save(self,name,obj):
        raw=json.dumps(obj).encode();(self.root/name).write_bytes(raw)
        return dict(path=name,bytes=len(raw),sha256=digest(raw))

    def test_rest_payload_and_comments_are_bound_not_only_hashed(self):
        issue=dict(number=1,body='original',comments=1)
        self.row['raw_artifacts']=[self.save('issue.json',issue),self.save('comments.json',self.row['comments'])]
        verify_snapshot(self.root,self.row)
        changed=copy.deepcopy(self.row);changed['comments'][0]['body']='fabricated confirmation'
        with self.assertRaises(ValueError):verify_snapshot(self.root,changed)
        changed=copy.deepcopy(self.row);changed['raw_artifacts'][0]['bytes']+=1
        with self.assertRaises(ValueError):verify_snapshot(self.root,changed)

    def test_connector_payload_keeps_its_distinct_representation(self):
        issue=dict(issue_number=1,body='original',comments=1)
        payload=dict(results=[dict(status='fulfilled',value=dict(structuredContent=dict(issue=issue))),
                              dict(status='fulfilled',value=dict(structuredContent=dict(comments=self.row['comments'])))])
        self.row['raw_artifacts']=[self.save('connector.json',payload)]
        verify_snapshot(self.root,self.row)
        changed=dict(self.row,body='answer added')
        with self.assertRaises(ValueError):verify_snapshot(self.root,changed)

    def test_failed_snapshot_history_is_preserved_without_admitting_input(self):
        obj=dict(body='original',lastEditedAt=None,userContentEdits=dict(totalCount=0))
        receipt=self.save('history.json',dict(data=dict(r0=dict(issue=obj))))
        hist=dict(id='a/b#1',raw_path=receipt['path'],raw_sha256=receipt['sha256'],
                  pointer='/data/r0/issue',status='unedited_body',original_body='original',original_body_sha256=digest(b'original'))
        verify_history(self.root,hist,self.row)
        verify_history(self.root,hist,dict(id='a/b#1',download_status='failed'))
        with self.assertRaises(ValueError):verify_history(self.root,hist,dict(self.row,body='changed'))
        obj['lastEditedAt']='2020-01-01';receipt=self.save('history.json',dict(data=dict(r0=dict(issue=obj))))
        hist['raw_sha256']=receipt['sha256']
        with self.assertRaises(ValueError):verify_history(self.root,hist,self.row)


if __name__=='__main__':unittest.main()
