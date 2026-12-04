## Linked issue

<!-- Closes #NN. Use the WP issue, or the decision/bug issue this PR resolves. -->

## Reproduction command

<!-- The exact command that reproduces the behaviour or result, e.g. `uv run python -m pytest -q tests/test_x.py`. -->

## Expected behaviour

<!-- What should happen, stated before looking at the evidence. For a study PR: hypothesis, control, cost, quality check and decision. -->

## Actual evidence

<!--
Paste what you observed: test output, run IDs, manifest paths.
Honesty labels apply to every number: REF (cited source), MEASURE (carries a run ID),
CALC (arithmetic), MODEL (simulator output, with its validation error), PROXY (measured
on a stand-in model, never presented as a GLM-5.3 result). A number without a label and
a source does not belong here. Published result numbers are rendered from run manifests.
-->

## Limitations

<!-- What this does not show or cover; known gaps; anything deferred to a new issue. -->

## Test evidence

<!-- Failing test first, then passing. Coverage on changed lines (diff-cover, at least 90%). Links to CI runs, including runs that show a gate failing on a planted defect, if this PR adds a gate. -->

## Independent review

<!--
Major PRs (label `major`, applied automatically from the path list in .github/labeler.yml)
need a review from a fresh Opus subagent at extra-high effort, given the diff and the spec
and not our conclusions, plus /code-review. Record here:
  - reviewer model and effort (e.g. opus, xhigh);
  - each finding;
  - how each finding was resolved (fixed in <commit>, or declined with a reason).
Replace this comment with that record. The review-record check fails on an empty section,
this comment alone, a bare TODO, a "pending, will update" note, or a record that does not name
the reviewer model ("Opus") and effort ("xhigh" or "extra-high").
For a PR that is not major, write: not required (not a major PR)
-->
