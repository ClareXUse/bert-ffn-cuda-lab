"""Explicit silver-category corrections, preserving the source taxonomy."""
from .data_audit import digest
from .freeze_dataset import mapped_category


def validate_original_review(snapshot, history, review):
    """Validate original-taxonomy candidates too; state='usable' is not evidence."""
    if not (snapshot['id'] == history['id'] == review['id']):
        raise ValueError('Case identity mismatch')
    if (snapshot.get('download_status') != 'downloaded' or snapshot.get('comments_complete') is not True
            or snapshot.get('is_pull_request')):
        raise ValueError('Complete issue required')
    if history.get('status') != 'unedited_body' or history.get('original_body') != snapshot['body']:
        raise ValueError('Verified initial body required')
    if review.get('state') != 'usable' or not review.get('family') or not review.get('finding'):
        raise ValueError('Explicit original-category review required')
    index = review.get('support_comment')
    if type(index) is not int or not -1 <= index < len(snapshot['comments']):
        raise ValueError('Invalid original-category support index')
    text = snapshot['body'] if index == -1 else snapshot['comments'][index]['body']
    quote = review.get('quote', '')
    if not isinstance(quote, str) or len(quote.strip()) < 10 or quote not in text:
        raise ValueError('Original-category support quote absent')
    start = text.index(quote)
    return dict(id=snapshot['id'], category=mapped_category(snapshot['root_cause_original']),
                family=review['family'], original_author_label=snapshot['root_cause_original'],
                input_view='initial_body_only', input_sha256=digest(snapshot['body'].encode()),
                support=[dict(comment=index, start=start, end=start + len(quote), quote_sha256=digest(quote.encode()))],
                confirmed_root_cause=None, training_approved=False,
                status='original_silver_category_pending_dedup_and_split',
                certainty='author_category_hypothesis_with_assistant_review_not_independent_expert_or_reproduction')


def validate_known_review(snapshot, history, review):
    if not (snapshot['id']==history['id']==review['id']):
        raise ValueError('Case identity mismatch')
    if (snapshot.get('download_status')!='downloaded' or snapshot.get('comments_complete') is not True
            or snapshot.get('is_pull_request')):
        raise ValueError('Complete issue required')
    if history.get('status')!='unedited_body' or history.get('original_body')!=snapshot['body']:
        raise ValueError('Verified initial body required')
    if review.get('decision')!='supported_category_correction' or review.get('category') not in {'compatibility','implementation'}:
        raise ValueError('Explicit registered category decision required')
    if (review.get('full_text_review') is not True or review.get('input_view')!='initial_body_only'
            or review.get('answer_leakage_checked') is not True or review.get('input_contains_answer') is not False):
        raise ValueError('Input and full-review checks required')
    if review.get('statement_kind') not in {'explicit_fix_statement','explicit_support_boundary'}:
        raise ValueError('Tentative fix suggestions do not approve a correction')
    for field in ('finding','correction_reason','contradiction_review','family','reviewer'):
        if not isinstance(review.get(field),str) or not review[field].strip():
            raise ValueError('Missing correction field: '+field)
    supports=review.get('support',[])
    if not supports:raise ValueError('Source support required')
    pointers=[]
    for item in supports:
        index=item.get('comment')
        if type(index) is not int or not 0<=index<len(snapshot['comments']):
            raise ValueError('Correction must cite a discussion comment')
        comment=snapshot['comments'][index]
        if comment.get('author_association') not in {'OWNER','MEMBER','COLLABORATOR'}:
            raise ValueError('Repository-associated statement required by this correction policy')
        quote=item.get('quote','');text=comment['body']
        if not isinstance(quote,str) or len(quote.strip())<10 or quote not in text:
            raise ValueError('Correction source quote absent')
        start=text.index(quote)
        pointers.append(dict(comment=index,start=start,end=start+len(quote),quote_sha256=digest(quote.encode()),
                             author_association=comment['author_association']))
    return dict(id=snapshot['id'],category=review['category'],family=review['family'],
        original_author_label=snapshot.get('root_cause_original'),input_view='initial_body_only',
        input_sha256=digest(snapshot['body'].encode()),support=pointers,
        statement_kind=review['statement_kind'],confirmed_root_cause=None,training_approved=False,
        status='corrected_silver_category_pending_dedup_and_split',
        certainty='assistant_adjudication_from_repository_statement_not_independent_expert_or_reproduction')
