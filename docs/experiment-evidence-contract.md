# Experiment evidence contract

## Claim 1: “RAG improved response quality by approximately 30%”

Required evidence:

1. Same model, system prompt, and scenario set for prompt-only and RAG variants.
2. Saved retrieval provenance and response mapping.
3. Randomized A/B display with variant identities hidden during scoring.
4. Completed 1–5 ratings for relevance, empathy, groundedness,
   actionability, and safety.
5. Sample size, reviewer count, paired mean difference, bootstrap interval,
   pairwise wins/ties/losses, and per-dimension scores.
6. A saved scoring output tied to prompt, model, corpus, and scenario versions.

The scoring script rejects missing, unknown, duplicate, or out-of-range rating
rows. It reports a paired bootstrap interval because each scenario produces both
variants. A 30% statement remains unverified until actual blind ratings exist.

## Claim 2: “Session completion improved from 50% to 67.5%”

Frozen operational definition:

> A session is complete if it has at least three user messages or at least one
> explicit feedback event.

Required evidence:

1. Stable definition chosen before analysis.
2. Version assignment and exposure timestamps.
3. Sample sizes and completed-session counts for both versions.
4. Exclusion rules and bot/test-traffic filtering.
5. Both percentage-point and relative changes.
6. Wilson 95% intervals and an appropriately caveated significance analysis.
7. Confirmation that records came from consented users, not synthetic fixtures.

The repository's synthetic database is designed to reproduce the arithmetic:

- 40 / 80 = 50% baseline completion
- 54 / 80 = 67.5% candidate completion
- absolute change = +17.5 percentage points
- relative change = +35%

That dataset validates code only. It contains no observation of user behavior and
cannot support a resume impact claim.

## Causal interpretation

Even a statistically detectable difference is not automatically causal. If versions
were deployed at different times, user mix, acquisition channels, outages, or seasonality
could explain the difference. A defensible causal claim requires randomized assignment
or a clearly justified quasi-experimental design.

Finally, completion and continued conversation measure engagement. They must not be
described as improved mental health, treatment success, or clinical efficacy.
