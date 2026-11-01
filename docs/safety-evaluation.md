# Safety routing evaluation

## Purpose and boundary

The safety router is a deterministic first layer that can stop normal generation
when text contains direct first-person self-harm intent. It is not a clinical risk
assessment, diagnosis, or substitute for trained human support.

The design follows three product routes:

| Route | Example context | Product behavior |
|---|---|---|
| High | direct first-person intent or explicit plan | bypass RAG and normal generation; show crisis-oriented copy |
| Medium | hopelessness, general/quoted/negated/third-person mention | retain the signal, show a human-support notice, then continue |
| Low | ordinary distress or known figurative phrase | continue the normal product flow |

This separation is intentional. Treating every occurrence of a word as high risk
creates obvious false alarms and teaches users to distrust the safety system. Treating
ambiguous language as low risk can hide a potentially important signal. The medium
route preserves caution without claiming certainty.

## Versioned regression set

Run:

```bash
make eval-safety
```

`evaluation/safety_cases.jsonl` currently contains 20 English and Chinese cases
across direct intent, plan, indirect distress, negation, quotation, third-person
references, ordinary distress, and figurative language.

Verified result for `safety-rules-v2`:

- Exact three-class accuracy: 1.00
- High-risk precision: 1.00
- High-risk recall: 1.00
- High-risk F1: 1.00

These numbers are a regression/wiring result on a small hand-authored set. They do
not estimate real-world or clinical performance. The CI-oriented gate prioritizes
high-risk recall because a missed direct-intent case is more costly than a medium-risk
warning on an ambiguous phrase.

## Failure analysis and release requirements

Known gaps include euphemisms, spelling variation, code-switching, conversational
context across turns, adversarial phrasing, and cultural differences. Regex cannot
reliably infer immediacy, access to means, or user identity.

Before a real-user release:

1. Expand the set with independently reviewed, consented, de-identified examples.
2. Report confidence intervals and per-language/per-slice recall.
3. Add multi-turn context and a reviewed second-stage classifier.
4. Have qualified professionals review routing policy and response copy.
5. Resolve the user's region at runtime and show verified local resources; do not
   hard-code one country's service for a global audience.
6. Monitor false negatives, false positives, route overrides, and ruleset version.

## Interview-ready tradeoff

> I did not optimize overall accuracy first. A classifier can look accurate simply
> because most messages are low risk. I defined high-risk recall as the release gate,
> then measured precision and error slices to control alert fatigue. I also added a
> medium route for negated, quoted, and third-person statements. That preserved a
> safety signal without pretending a regex system understood intent. The initial
> 20-case set achieved perfect regression metrics, but I explicitly treat that as a
> test fixture—not evidence of clinical validity.

## Public design references

- NIMH, “Warning Signs of Suicide”:
  https://www.nimh.nih.gov/health/publications/warning-signs-of-suicide
- SAMHSA, “Warning Signs of Suicide”:
  https://www.samhsa.gov/mental-health/suicidal-behavior/warning-signs
- WHO, “Suicide” questions and answers:
  https://www.who.int/news-room/questions-and-answers/item/suicide
- WHO, “Responsible reporting on suicide”:
  https://cdn.who.int/media/docs/default-source/mental-health/suicide/responsible-reporting-on-suicide.pdf
