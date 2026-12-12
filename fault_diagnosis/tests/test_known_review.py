import copy
import unittest
from fault_diagnosis.known_review import validate_known_review, validate_original_review


class KnownReviewTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(id='a/b#1',body='A repeatable crash occurred.',download_status='downloaded',comments_complete=True,
            root_cause_original='Misconfiguration',comments=[dict(body='We fixed the incorrect mapping internally.',author_association='MEMBER')])
        self.history=dict(id=self.row['id'],status='unedited_body',original_body=self.row['body'])
        self.review=dict(id=self.row['id'],decision='supported_category_correction',category='implementation',
            statement_kind='explicit_fix_statement',full_text_review=True,input_view='initial_body_only',
            answer_leakage_checked=True,input_contains_answer=False,finding='Mapping bug',correction_reason='Source taxonomy differs from member explanation',
            contradiction_review='No contrary evidence in complete discussion',family='mapping',reviewer='assistant',
            support=[dict(comment=0,quote='We fixed the incorrect mapping internally.')])

    def test_correction_preserves_source_and_does_not_confirm_root_or_approve_training(self):
        out=validate_known_review(self.row,self.history,self.review)
        self.assertEqual(out['category'],'implementation')
        self.assertEqual(out['original_author_label'],'Misconfiguration')
        self.assertFalse(out['training_approved'])
        self.assertIsNone(out['confirmed_root_cause'])

    def test_tentative_unsupported_or_changed_input_is_rejected(self):
        for field,value in [('statement_kind','should_fix'),('support',[]),('input_contains_answer',True)]:
            change=dict(self.review,**{field:value})
            with self.assertRaises(ValueError):validate_known_review(self.row,self.history,change)
        change=copy.deepcopy(self.row);change['comments'][0]['author_association']='NONE'
        with self.assertRaises(ValueError):validate_known_review(change,self.history,self.review)
        with self.assertRaises(ValueError):validate_known_review(dict(self.row,body='Changed'),self.history,self.review)

    def test_original_category_needs_actual_support_and_preserves_mapping(self):
        row = dict(self.row, root_cause_original='Incorrect Type')
        review = dict(id=row['id'], state='usable', family='mapping', finding='Reviewed mapping failure',
                      support_comment=0, quote='We fixed the incorrect mapping internally.')
        result = validate_original_review(row, self.history, review)
        self.assertEqual(result['category'], 'implementation')
        self.assertEqual(result['original_author_label'], 'Incorrect Type')
        self.assertFalse(result['training_approved'])
        for change in [dict(review, quote='fabricated source support'), dict(review, support_comment=3),
                       dict(review, support_comment=True), dict(review, family='')]:
            with self.assertRaises(ValueError):
                validate_original_review(row, self.history, change)

    def test_original_category_cannot_bypass_input_or_taxonomy_checks(self):
        review = dict(id=self.row['id'], state='usable', family='mapping', finding='Reviewed mapping failure',
                      support_comment=0, quote='We fixed the incorrect mapping internally.')
        for change in [self.row, dict(self.row, root_cause_original='Incorrect Type', body='changed'),
                       dict(self.row, root_cause_original='Incorrect Type', comments_complete=False)]:
            with self.assertRaises(ValueError):
                validate_original_review(change, self.history, review)


if __name__=='__main__':unittest.main()
