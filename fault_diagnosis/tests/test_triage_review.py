import copy
import unittest
from fault_diagnosis.triage_review import validate_review


class TriageReviewTests(unittest.TestCase):
    def setUp(self):
        self.snapshot=dict(id='a/b#1',body='The logs were not provided.',download_status='downloaded',
                           comments_complete=True,comments=[dict(body='Please provide the complete error log.')],
                           root_cause_original='Misconfiguration')
        self.history=dict(id='a/b#1',status='unedited_body',original_body=self.snapshot['body'])
        self.review=dict(id='a/b#1',decision='abstention_candidate',abstention_type='insufficient_evidence',
                         full_text_review=True,input_view='initial_body_only',answer_leakage_checked=True,
                         input_contains_answer=False,finding='No failure evidence in input',
                         contradiction_review='All comments checked; no contrary diagnostic-time evidence',
                         reviewer='assistant',missing_information=['Actual error log'],
                         support=[dict(comment=0,quote='Please provide the complete error log.')])

    def test_category_is_not_auto_converted_or_training_approved(self):
        with self.assertRaises(ValueError):validate_review(self.snapshot,self.history,dict(id='a/b#1'))
        result=validate_review(self.snapshot,self.history,self.review)
        self.assertEqual(result['category'],'unknown')
        self.assertFalse(result['training_approved'])
        self.assertEqual(result['original_author_label'],'Misconfiguration')

    def test_missing_information_and_source_support_are_mandatory(self):
        for field,value in [('missing_information',[]),('support',[]),('input_contains_answer',True)]:
            review=copy.deepcopy(self.review);review[field]=value
            with self.assertRaises(ValueError):validate_review(self.snapshot,self.history,review)
        review=copy.deepcopy(self.review);review['support'][0]['quote']='This was never in the source.'
        with self.assertRaises(ValueError):validate_review(self.snapshot,self.history,review)

    def test_changed_input_or_partial_comments_cannot_enter(self):
        changed=dict(self.snapshot,body=self.snapshot['body']+' Answer added later.')
        with self.assertRaises(ValueError):validate_review(changed,self.history,self.review)
        with self.assertRaises(ValueError):validate_review(dict(self.snapshot,comments_complete=False),self.history,self.review)
        with self.assertRaises(ValueError):validate_review(dict(self.snapshot,is_pull_request=True),self.history,self.review)


if __name__=='__main__':unittest.main()
