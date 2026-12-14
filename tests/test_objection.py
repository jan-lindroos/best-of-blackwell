import numpy as np
import pandas as pd

from blackwell_ita import cli
from blackwell_ita.objection import (
    BASELINES,
    blind,
    dissenter,
    lorenz_dominates,
    objection_rows,
    summary,
)


def bradley_terry(rewards: np.ndarray) -> np.ndarray:
    """A reciprocal (group, candidate, candidate) tensor from (group, candidate) rewards."""
    return 1 / (1 + np.exp(rewards[:, None, :] - rewards[:, :, None]))


def pools(seed: int, count: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {f"q{k}": bradley_terry(rng.normal(size=(3, 5))) for k in range(count)}


def test_blind_shrinks_only_the_groups_strong_preferences():
    gold = bradley_terry(np.array([[0.0, 2.0, 0.1], [0.0, 1.0, 2.0]]))
    proxy = bradley_terry(np.array([[0.0, 1.5, 0.2], [0.0, 1.2, 1.8]]))
    strong = np.abs(gold[1] - 0.5) > 0.2
    assert strong.any() and not strong.all()

    assert np.allclose(blind(proxy, gold, 1, 0.0), proxy)
    flattened = blind(proxy, gold, 1, 1.0)
    inverted = blind(proxy, gold, 1, 2.0)
    assert np.allclose(flattened[1][strong], 0.5)
    assert np.allclose(inverted[1][strong], 1 - proxy[1][strong])
    for blinded in (flattened, inverted):
        assert np.array_equal(blinded[0], proxy[0])
        assert np.array_equal(blinded[1][~strong], proxy[1][~strong])
        assert np.allclose(blinded + blinded.swapaxes(1, 2), 1)


def test_the_dissenter_ranks_the_candidates_against_the_rest():
    rewards = np.array(
        [[0.0, 1, 2, 3], [0, 1.2, 2, 2.9], [3, 2, 1, 0], [0, 0.9, 2.1, 3]]
    )
    assert dissenter(bradley_terry(rewards)) == 2


def test_lorenz_dominance_is_strict_and_ignores_who_gets_what():
    assert lorenz_dominates([0.6, 0.5], [0.5, 0.5])
    assert lorenz_dominates([0.5, 0.7], [0.6, 0.5])
    assert not lorenz_dominates([0.5, 0.5], [0.5, 0.5])
    # Equal totals but less equal: the worse-off group decides
    assert not lorenz_dominates([0.4, 0.8], [0.6, 0.6])
    assert lorenz_dominates([0.6, 0.6], [0.4, 0.8])


def test_rows_grade_every_method_and_summary_counts_against_rob():
    gold = pools(0, 2)
    proxy = {key: blind(tensor, tensor, 0, 0.3) for key, tensor in gold.items()}
    other = pools(1, 2)
    rows = objection_rows(proxy, other, gold, ["q0", "q1"], [0.0, 2.0])

    methods = [*BASELINES, "rob"]
    assert len(rows) == 2 * 2 * len(methods)
    assert set(rows["method"]) == set(methods)
    assert rows["gold_welfare"].between(0, 0.5 + 1e-9).all()

    table = summary(rows)
    assert len(table) == 2 * len(methods)
    counts = table[["rob_dominates", "rob_dominated"]].to_numpy()
    assert (counts[table["method"].to_numpy() == "rob"] == 0).all()
    assert (counts <= 2).all()


def test_cli_prints_the_summary_and_saves_the_rows(tmp_path, capsys):
    for name, seed in [("proxy", 2), ("other", 3), ("gold", 4)]:
        tensors = pools(seed, 2)
        np.savez(tmp_path / f"{name}.npz", q0=tensors["q0"], q1=tensors["q1"])
    cli.main(
        [
            "objection",
            str(tmp_path / "proxy.npz"),
            "--other",
            str(tmp_path / "other.npz"),
            "--gold",
            str(tmp_path / "gold.npz"),
            "--severity",
            "1",
            "--question",
            "q1",
            "--rows",
            str(tmp_path / "rows.csv"),
        ]
    )
    printed = capsys.readouterr().out
    assert "robust_nash" in printed and "rob_dominates" in printed
    rows = pd.read_csv(tmp_path / "rows.csv")
    assert set(rows["question"]) == {"q1"} and len(rows) == len(BASELINES) + 1
