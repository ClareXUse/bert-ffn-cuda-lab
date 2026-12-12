"""Validate explicit abstention adjudications without converting source labels."""
from .data_audit import digest

TYPES = {'normal_behavior', 'configuration_only', 'insufficient_evidence', 'ambiguous_boundary'}


def validate_review(snapshot, history, review):
    if not (snapshot['id'] == history['id'] == review['id']):
        raise ValueError('Mismatched case identity')
    if (snapshot.get('download_status') != 'downloaded' or snapshot.get('comments_complete') is not True
            or snapshot.get('is_pull_request')):
        raise ValueError('Incomplete issue or comments')
    if history.get('status') != 'unedited_body' or history.get('original_body') != snapshot.get('body'):
        raise ValueError('Initial input not verified or changed')
    if review.get('decision') != 'abstention_candidate' or review.get('abstention_type') not in TYPES:
        raise ValueError('Explicit supported abstention adjudication required')
    if review.get('full_text_review') is not True or review.get('input_view') != 'initial_body_only':
        raise ValueError('Full text review and exact input view required')
    if review.get('answer_leakage_checked') is not True or review.get('input_contains_answer') is not False:
        raise ValueError('Input answer leakage check missing or failed')
    for field in ('finding', 'contradiction_review', 'reviewer'):
        if not isinstance(review.get(field), str) or not review[field].strip():
            raise ValueError('Missing adjudication field: ' + field)
    missing = review.get('missing_information', [])
    if not isinstance(missing, list) or any(not isinstance(v, str) or not v.strip() for v in missing):
        raise ValueError('Missing information must be an explicit list')
    if review['abstention_type'] == 'insufficient_evidence' and not missing:
        raise ValueError('Insufficient evidence needs specific missing information')
    supports = review.get('support', [])
    if not supports:
        raise ValueError('Source support required; author category alone is not evidence')
    pointers = []
    for item in supports:
        index = item.get('comment')
        if type(index) is not int or index < -1 or index >= len(snapshot['comments']):
            raise ValueError('Invalid source comment index')
        text = snapshot['body'] if index == -1 else snapshot['comments'][index]['body']
        quote = item.get('quote', '')
        if not isinstance(quote, str) or len(quote.strip()) < 10 or quote not in text:
            raise ValueError('Support quote absent from declared source')
        start = text.index(quote)
        pointers.append(dict(comment=index,start=start,end=start+len(quote),quote_sha256=digest(quote.encode())))
    return dict(id=snapshot['id'],category='unknown',abstention_type=review['abstention_type'],
                input_view=review['input_view'],input_sha256=digest(snapshot['body'].encode()),
                original_author_label=snapshot.get('root_cause_original'),support=pointers,
                confirmed_root_cause=None,training_approved=False,
                status='review_validated_pending_rights_dedup_and_split',
                certainty='assistant_adjudication_not_independent_expert',
                missing_information=missing)
