"""
Utility functions
"""

from pathlib import Path

import pandas as pd


##### Order format helpers #####
def join_order(order):
    return "+".join(order)


def split_order(value):
    return tuple(str(value).split("+"))


def as_order_tuple(value):
    if isinstance(value, str):
        return split_order(value)
    return tuple(value)


def cascade_key(order):
    order = as_order_tuple(order)
    if len(set(order)) != len(order):
        raise ValueError(f"cascade has duplicate filters: {join_order(order)}")
    return frozenset(order)


##### Cascade profile helpers #####
def load_cascade_profile(cascade_profile_path):
    path = Path(cascade_profile_path)
    if not path.exists():
        raise FileNotFoundError(f"cascade profile not found: {path}")

    profile = pd.read_csv(path)
    required = {"filters", "k", "point_order", "q1_regret"}
    missing = required - set(profile.columns)
    if missing:
        raise ValueError(f"cascade profile missing columns: {sorted(missing)}")
    return profile


def select_target_cascade(cascade_profile, target_cascade=None):
    if target_cascade is not None:
        target_key = cascade_key(target_cascade)
        matches = [
            split_order(cascade_id)
            for cascade_id in cascade_profile["filters"]
            if cascade_key(cascade_id) == target_key
        ]
        if len(matches) != 1:
            target_id = join_order(as_order_tuple(target_cascade))
            raise ValueError(
                f"target cascade {target_id} matched {len(matches)} profile rows"
            )
        return matches[0]

    ranked = cascade_profile.dropna(subset=["q1_regret"]).sort_values(
        "q1_regret",
        ascending=False,
    )
    if ranked.empty:
        raise ValueError("cascade profile has no finite q1_regret values")
    return split_order(ranked.iloc[0]["filters"])
