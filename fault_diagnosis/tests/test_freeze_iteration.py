import json
import unittest
from fault_diagnosis.data_audit import digest
from fault_diagnosis.freeze_dataset import admitted_snapshot_matches


class FreezeBindingTests(unittest.TestCase):
    def test_packet_binding_accepts_native_delimiters_but_rejects_changed_text(self):
        rows=[dict(id='a',body='first\nsecond'),dict(id='b',body='not admitted')]
        raw=(json.dumps(rows[0],ensure_ascii=False)+'\n').encode()
        for packet in (raw,raw.replace(b'\n',b'\r\n')):
            self.assertTrue(admitted_snapshot_matches(rows,{'a'},digest(packet)))
        rows[0]['body']='changed'
        self.assertFalse(admitted_snapshot_matches(rows,{'a'},digest(raw)))


if __name__=='__main__':unittest.main()
