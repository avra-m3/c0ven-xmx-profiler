# ADR-0011: adapt the timing budget across regimes

**Status:** accepted

An opt-in budget limits exploration dispatch pairs, not compilation, numerical checks or holdout.
The exploration starts with maximin spacing over ordinal schedule axes. It alternates spacing
with neighbours of leaders in distinct regime and residency groups. Candidate elimination and
confirmation remain local as defined in [ADR-0010](0010-regime-timing.md).

Recheck production in every timing batch. Record the tested schedules and batch references,
the selections that performance influenced, and untimed schedules. Do not infer the winner
outside measured cases. A crossover is only a bracket between two measured cases within one
phase, with stable evidence on both sides and other conditions fixed.
