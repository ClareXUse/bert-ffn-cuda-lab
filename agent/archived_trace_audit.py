"""Replay public runs sealed before the two P85 Trace phrasing changes."""

import re
from unittest.mock import patch

from .release_evaluation import audit_cells
from .trace_requests import trace_request


P85_PHRASES = re.compile(
    r"\bunion of (?:cuda )?kernel (?:execution )?intervals?\b"
    r"|\buncovered time (?:inside|within) the kernel span\b",
    re.IGNORECASE,
)


def prior_trace_request(question, cohort, sources, allowed):
    # The former parser treated these phrases as prose. Retain their positions and all other cues.
    masked = P85_PHRASES.sub(lambda match: " " * len(match[0]), question)
    return trace_request(masked, cohort, sources, allowed)


def audit_archived_cells(*args):
    with patch("agent.release_evaluation.trace_request", prior_trace_request):
        return audit_cells(*args)
