"""Objection blindness: a proxy that misses one participant's strong objections.

The dissenter is the participant whose gold win rates agree least with the
others'. Their proxy preferences are shrunk toward indifference wherever gold
is decisive: severity 1 flattens the dissenter's strong objections and
preferences to 1/2, severity 2 inverts them. The other participants keep their
real proxy preferences. Every method selects on the blinded proxy and is
graded on the gold.

RoB's per-participant error budget is the RMS disagreement between the
blinded proxy and a second proxy that does not share the failure, so it needs
no gold.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from blackwell_ita.rob import RoB
from blackwell_ita.selection import (
    blackwell_winner,
    geometric_mean,
    max_mean_win_rate,
    maximin,
    robust_nash_winner,
)

SEVERITIES = (0.0, 1.0, 1.5, 2.0)
# Gold preferences further than this from 1/2 count as strong
MARGIN = 0.2
# Welfare differences of interest are about 0.01, and tighter RoB solves stall
TOLERANCE = 1e-3
BASELINES = {
    "max_mean_win_rate": max_mean_win_rate,
    "maximin": maximin,
    "blackwell": blackwell_winner,
    "robust_nash": robust_nash_winner,
}


def dissenter(gold: np.ndarray) -> int:
    """The group whose win rates against a uniform opponent agree least with the rest."""
    rates = gold.mean(axis=2)
    agreement = [
        np.corrcoef(rates[group], np.delete(rates, group, axis=0).mean(axis=0))[0, 1]
        for group in range(len(rates))
    ]
    return int(np.argmin(agreement))


def blind(
    proxy: np.ndarray, gold: np.ndarray, group: int, severity: float
) -> np.ndarray:
    """The proxy with one group's strong gold preferences shrunk toward 1/2.

    Entries where gold is further than ``MARGIN`` from 1/2 move to
    1/2 + (1 - severity) * (proxy - 1/2). The mask is symmetric, so a
    reciprocal proxy stays reciprocal.
    """
    blinded = proxy.copy()
    strong = np.abs(gold[group] - 0.5) > MARGIN
    blinded[group][strong] = 0.5 + (1 - severity) * (proxy[group][strong] - 0.5)
    return blinded


def rms(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Per-group root mean square difference of two preference tensors."""
    return np.sqrt(((first - second) ** 2).mean(axis=(1, 2)))


def objection_rows(
    proxy: Mapping[str, np.ndarray],
    other: Mapping[str, np.ndarray],
    gold: Mapping[str, np.ndarray],
    questions: Sequence[str],
    severities: Sequence[float] = SEVERITIES,
) -> pd.DataFrame:
    """One row per question, severity and method, graded on the gold.

    ``proxy`` is blinded and selects; ``other`` only sets RoB's budget.
    ``win_rates`` holds each group's gold win rate against a uniform opponent.
    """
    rows = []
    for question in questions:
        reference = gold[question]
        group = dissenter(reference)
        for severity in severities:
            tensor = blind(proxy[question], reference, group, severity)
            epsilon = rms(tensor, other[question])
            policies = {name: method(tensor) for name, method in BASELINES.items()}
            policies["rob"] = RoB(tensor).solve(epsilon, tolerance=TOLERANCE).policy
            for method, policy in policies.items():
                against = np.einsum("i,gij->gj", policy, reference)
                win_rates = against.mean(axis=1)
                rows.append(
                    {
                        "question": question,
                        "dissenter": group,
                        "severity": severity,
                        "method": method,
                        "gold_welfare": geometric_mean(against).min(),
                        "worst_win_rate": win_rates.min(),
                        "win_rates": win_rates.tolist(),
                        "support": int((policy > 1e-3).sum()),
                    }
                )
    return pd.DataFrame(rows)


def lorenz_dominates(first: Sequence[float], second: Sequence[float]) -> bool:
    """Whether the first profile generalised-Lorenz dominates the second."""
    gap = np.cumsum(np.sort(first)) - np.cumsum(np.sort(second))
    return bool((gap >= -1e-9).all() and (gap > 1e-9).any())


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per severity and method: mean gold welfare and worst win rate, and how
    many questions RoB's win rates Lorenz-dominate the method's, or the reverse."""
    keys = ["question", "severity"]
    rob = rows[rows["method"] == "rob"].set_index(keys)[["win_rates"]]
    joined = rows.join(rob, on=keys, rsuffix="_rob")
    pairs = list(zip(joined["win_rates_rob"], joined["win_rates"]))
    joined["rob_dominates"] = [lorenz_dominates(rob, other) for rob, other in pairs]
    joined["rob_dominated"] = [lorenz_dominates(other, rob) for rob, other in pairs]
    return (
        joined.groupby(["severity", "method"], sort=False)
        .agg(
            gold_welfare=("gold_welfare", "mean"),
            worst_win_rate=("worst_win_rate", "mean"),
            support=("support", "mean"),
            rob_dominates=("rob_dominates", "sum"),
            rob_dominated=("rob_dominated", "sum"),
        )
        .reset_index()
    )
