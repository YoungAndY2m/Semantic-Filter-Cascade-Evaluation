"""Policy-formula effect at exact marginal inputs."""

from __future__ import annotations


# exact_policy: exact oracle selectivity + current policy
# exact_both: exact oracle selectivity + both (selectivity + cost) policy

def policy_effect(
    exact_policy_overhead: float,
    exact_both_overhead: float,
) -> float:
    return float(exact_policy_overhead) - float(exact_both_overhead)
