import unittest
from fault_diagnosis.short_label import ShortLabel


class Tokenizer:
    def encode(self,text,**kwargs):return [ord(c) for c in text]
    def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)
    def apply_chat_template(self,messages,**kwargs):
        return self.encode('\n'.join(m['role']+':'+m['content'] for m in messages)+'assistant:')


class ShortLabelTests(unittest.TestCase):
    def test_retrieval_cannot_index_heldout_or_comments(self):
        rows=[dict(id='train-a',split='train',input='CUDA unsupported hardware',category='compatibility',target_text='repair secret'),
              dict(id='train-b',split='train',input='Cache error concurrent request',category='implementation'),
              dict(id='poison',split='test',input='CUDA unsupported hardware',category='implementation')]
        method=ShortLabel(Tokenizer(),rows,retrieval=True)
        ids,visible,neighbors=method.prepare('CUDA unsupported hardware')
        rendered=method.tokenizer.decode(ids)
        self.assertEqual(set(neighbors),{'train-a','train-b'})
        self.assertNotIn('repair secret',rendered)
        self.assertEqual([r['id'] for r in method.train],['train-a','train-b'])
        self.assertLessEqual(len(ids),2016)

    def test_long_incident_stays_inside_shared_budget(self):
        text='\n'.join('CUDA Error at layer '+str(i) for i in range(1000))
        for mode in ('raw','evidence'):
            method=ShortLabel(Tokenizer(),mode=mode)
            ids,visible,neighbors=method.prepare(text)
            self.assertLessEqual(len(ids),2016)
            self.assertTrue(visible)
            self.assertEqual(neighbors,[])

    def test_empty_train_retrieval_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'training records'):
            ShortLabel(Tokenizer(),[dict(split='dev')],retrieval=True)


if __name__=='__main__':unittest.main()
