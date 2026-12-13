"""Arms of the existing-optimizer experiment, in raw column order."""

COST_MODELS = ("pz", "kappa", "pairwise")


def arms(regimes, seeds):
    """(arm_id, regime, cost_model, seed) per raw column: Simple, then regime x cost model x seed.

    arm_id follows existing_SQPE's score.py: pz_<regime> for PZ's own cost model, pz_<model>_<regime> for the
    kappa / pairwise cost models plugged into PZ's optimizer.  Without statistics (PZ's default regime) all three
    keep the written order, so that regime is the Simple column.
    """
    out = [("simple", "none", "simple", -1)]
    for regime in regimes:
        for model in COST_MODELS:
            arm = f"pz_{regime}" if model == "pz" else f"pz_{model}_{regime}"
            out += [(arm, regime, model, seed) for seed in seeds]
    return out
