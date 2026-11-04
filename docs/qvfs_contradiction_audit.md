# QVFS Contradiction Audit

This documents the behavior of `Services/QVFSService.py` in the current local
repository. It does not establish that an independently modified server copy
uses identical code. The production scoring logic was not changed by this audit.

## Complete Rule Set

All nine token pairs are symmetric:

| Token A | Token B |
|---|---|
| inside | outside |
| indoor | outdoor |
| indoors | outdoors |
| day | night |
| black | white |
| standing | sitting |
| sitting | lying |
| laying | standing |
| grass | floor |

No additional synonyms, inflections, or entity/attribute associations are inferred.
For example, `lying`/`standing` is not a listed pair, although `laying`/`standing` is.
Any matched pair sets the binary flag to 1. Multiple matches do not increase it.
With delta=0.5, the total QVFS score is reduced by 0.5 once.

## Negation Cues

Both query and fact are processed by the same `tokenize()` function: lowercase,
regex `[a-z0-9]+`, discard tokens of length <= 2 and the fixed stop words, then
return a token set. The code declares `{no, not, without}` as cues, but `no` is
removed by the length filter, leaving only `not` and `without` operational.

If no opposite pair has already matched, the negation branch returns 1 when:

1. The normalized query and fact have at least one shared token.
2. The fact's normalized tokens contain `not` or `without`.

It does not resolve which predicate is negated, compare query/fact polarity,
or require overlap on non-negation content words. It does not automatically
penalize a fact merely because it is stored in `negative_facts`.

## Executed Characterization Cases

| Query | Fact | Current flag | Interpretation |
|---|---|---:|---|
| a woman feeding a bird | no other people | 0 | No conflict detected; `no` was removed. |
| other people are visible | no other people | 0 | Missed contradiction; `no` was removed. |
| a person without a hat | a person without a hat | 1 | False positive from the generic negation rule. |
| a person standing | a person sitting | 1 | Listed opposite pair. |
| a person not sitting | a person standing | 1 | False positive: negation scope is ignored by the pair rule. |
| a black shirt | white pants | 1 | False positive: attributes of different entities are not distinguished. |

These cases characterize the existing implementation; the failing semantic
cases are limitations, not desired behavior. The LaTeX appendix is supplied in
`docs/qvfs_contradiction_appendix.tex`.

## Suggested Response To Comment 19

> Thank you for raising this issue. We will list the complete nine-pair rule set
> and the exact negation logic in the appendix. Auditing the current implementation
> revealed two limitations. First, the shared token-length filter removes `no`, so
> a fact such as "no other people" does not activate the negation rule, even when
> it conflicts with a query asserting the presence of other people. Second, the
> surviving cues `not` and `without` are handled using token overlap without
> negation-scope resolution, which can incorrectly penalize compatible query-fact
> pairs. We will therefore describe this component as a lightweight heuristic
> conflict flag and explicitly document its false-positive and false-negative
> cases, rather than claiming general semantic contradiction detection.

Changing these rules would change QVFS selection and potentially subsequent
interactive trajectories. Such a correction must be versioned and evaluated
separately; existing results should continue to describe the implementation
that produced them.

Reproduce the characterization checks:

```powershell
python -m unittest discover -s tests -p test_qvfs_contradiction_characterization.py
```
