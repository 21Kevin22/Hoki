# Concept (layer 3)

**Question**: can a frozen VLA (pi0.5, LIBERO) be made to stop disturbing objects it should not touch, without losing task success,
by a run-time layer that predicts the consequences of its next actions?

**Current claim (2026-11-27, see RESULTS (20))**: predicting which bystanders the next 8 actions would move (privileged sim copy)
and, only then, bending pi0.5's own flow-matching sampling away from them (CQBG) keeps task success at the no-layer level
(61/105) while raising safe success 26 -> 43/105. Stopping (CQB, fences), choosing among samples (13) and slowing down (18) did not.

**Open questions (in order)**: (21) is the gain from the guidance gradient or from re-sampling (CQBR0)? Does it survive without
privileged information (CQBG-L, the (19) distilled predictor)? (22) does a post-hoc version help OpenVLA-OFT, which has no sampling loop?

**Scope / paper**: road 1 = the upper-bound consequence-gated guidance paper with the negative findings (hidden objects, visibility,
candidate selection, held / released objects); road 2 = privilege-free prediction, as far as (19)/(21) carry it.
Evaluation: TSR, SSR, collision-free (CAR) on the own clutter / microwave scenes; SafeLIBERO once on the main-line server.

**Out of scope without Kevin's approval**: new training runs, changing conditions or criteria after seeing results, using the
main-line evaluation data on this server.
