import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fault_diagnosis.data_audit import digest, write_json, write_jsonl
from fault_diagnosis.experiment import load_dataset, target_example, metrics
from fault_diagnosis.modeling import parse_output, cited_result
from fault_diagnosis.serving import Manager


class ExperimentTests(unittest.TestCase):
    def test_only_target_tokens_contribute_loss(self):
        class Tokenizer:
            eos_token_id = 9
            def encode(self, text, **kwargs):
                self.answer = text
                return [4, 5, 6]
        tokenizer = Tokenizer()
        with patch('fault_diagnosis.experiment.prompt_ids', return_value=[1, 2, 3]):
            ids, labels = target_example(tokenizer, 'incident', 'compatibility')
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6, 9])
        self.assertEqual(labels, [-100, -100, -100, 4, 5, 6, 9])
        self.assertEqual(json.loads(tokenizer.answer), {'category':'compatibility'})

    def test_invalid_output_is_abstention_and_counts_as_error(self):
        for text in ('{"category":"fixed"}', '```json\n{"category":"compatibility"}\n```',
                     '{"category":"compatibility","reason":"invented"}', '{"category":[]}'):
            self.assertEqual(parse_output(text), ('unknown', False))
        result = metrics([dict(reference='compatibility', prediction='unknown', json_valid=False),
                          dict(reference='implementation', prediction='implementation', json_valid=True)])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['macro_f1'], .5)
        self.assertEqual(result['unknown_rate'], .5)

    def test_tampering_and_cross_split_group_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[dict(id='a',category='compatibility',training_approved=True,group='g',split='train'),
                  dict(id='b',category='implementation',training_approved=True,group='g',split='test')]
            write_jsonl(root/'dataset.jsonl',rows)
            write_json(root/'freeze.json',{'sha256':{'dataset.jsonl':digest((root/'dataset.jsonl').read_bytes())}})
            with self.assertRaisesRegex(ValueError,'Group leakage'):load_dataset(root)
            (root/'dataset.jsonl').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Frozen dataset changed'):load_dataset(root)

    def test_citations_are_input_substrings_and_not_claimed_causes(self):
        text='hello\nCUDA Error: unsupported backend\nversion 1.0'
        result=cited_result('compatibility',text)
        self.assertIsNone(result['confirmed_root_cause'])
        self.assertEqual(result['certainty'],'hypothesis')
        for item in result['evidence']:
            self.assertTrue(text.splitlines()[item['line']-1].startswith(item['quote']))
        truncated=cited_result('unknown',text,'hello')
        self.assertEqual(truncated['evidence'],[{'line':1,'quote':'hello'}])
        self.assertEqual(truncated['evidence_scope'],'model_visible_input')

    def test_http_validation_stream_contract_and_duplicate(self):
        from fastapi.testclient import TestClient
        from fault_diagnosis.serving import create_app
        def backend(job,emit):
            emit({'text':'{}'})
            return {'diagnosis':cited_result('unknown',job.text)}
        with TestClient(create_app(backend)) as client:
            self.assertEqual(client.get('/health').status_code,200)
            self.assertEqual(client.post('/diagnose',json={'incident':''}).status_code,422)
            self.assertEqual(client.post('/requests/missing/cancel').status_code,404)
            response=client.post('/diagnose',json={'request_id':'example','incident':'CUDA Error'})
            self.assertEqual(response.status_code,200)
            events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
            self.assertEqual(events[0]['event'],'accepted')
            self.assertEqual(events[-1]['state'],'completed')
            self.assertEqual(events[-1]['diagnosis']['category'],'unknown')
            self.assertEqual(client.post('/diagnose',json={'request_id':'example','incident':'another'}).status_code,409)


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_collection_and_queued_cancel(self):
        class Backend:
            sizes=[]
            def batch(self,jobs,emit):
                self.sizes.append(len(jobs))
                return [{'job':j.id} for j in jobs]
        backend=Backend();manager=Manager(backend,batch_size=4,batch_wait_ms=5)
        manager.worker=asyncio.create_task(manager.run())
        try:
            jobs=[manager.submit(str(i),'incident',2) for i in range(4)]
            manager.cancel('1')
            async def completed():
                while any(j.state in ('queued','running') for j in jobs):await asyncio.sleep(.002)
            await asyncio.wait_for(completed(),1)
            self.assertEqual(backend.sizes,[3])
            event=await jobs[0].events.get()
            self.assertGreaterEqual(event['queue_seconds'],.004)
            self.assertEqual(jobs[1].state,'cancelled')
            self.assertEqual([j.state for j in (jobs[0],jobs[2],jobs[3])],['completed']*3)
        finally:await manager.close()

    async def test_backpressure_cancel_active_timeout_and_recovery(self):
        started=threading.Event()
        active=0
        maximum=0
        def backend(job, emit):
            nonlocal active,maximum
            active+=1; maximum=max(maximum,active);started.set()
            try:
                if job.text=='block':
                    while not job.stop.wait(.002):
                        if time.perf_counter()>=job.deadline:break
                if job.text=='fail':raise RuntimeError('injected failure')
                emit({'text':'token'})
                return {'ok':True}
            finally:active-=1
        manager=Manager(backend,queue_limit=1)
        manager.worker=asyncio.create_task(manager.run())
        try:
            first=manager.submit('first','block',2)
            await asyncio.wait_for(asyncio.to_thread(started.wait),1)
            queued=manager.submit('queued','unused',2)
            with self.assertRaises(OverflowError):manager.submit('overflow','unused',2)
            with self.assertRaises(ValueError):manager.submit('first','unused',2)
            manager.cancel('queued')
            self.assertEqual(queued.state,'cancelled')
            self.assertEqual(len(manager.pending),0)
            expired=manager.submit('expired','unused',-.01)
            manager.cancel('first')
            async def terminal(job):
                while job.state in ('queued','running'):await asyncio.sleep(.005)
            await asyncio.wait_for(terminal(first),1)
            await asyncio.wait_for(terminal(expired),1)
            self.assertEqual(expired.state,'timeout')
            failed=manager.submit('failure','fail',2)
            await asyncio.wait_for(terminal(failed),1)
            recovered=manager.submit('recovered','ok',2)
            await asyncio.wait_for(terminal(recovered),1)
            self.assertEqual(failed.state,'failed')
            self.assertEqual(recovered.state,'completed')
            self.assertEqual(maximum,1)
            self.assertEqual(first.text,'')
        finally:await manager.close()


if __name__=='__main__':unittest.main()
