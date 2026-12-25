"""User stories: record trial Sharpe ratios from a real Optuna study.

Skipped unless the optional ``optuna`` extra is installed. Each story runs a
real study, so it fails where a user's ``study.optimize`` would fail.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from purgedcv.optuna_integration import TrialSharpeRecorder

optuna = pytest.importorskip("optuna")
pytestmark = pytest.mark.e2e


@pytest.fixture(autouse=True)
def _quiet_optuna() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def test_user_story_multi_objective_study_is_not_aborted() -> None:
    """A two-objective study with the recorder as callback runs to the end."""

    def objective(trial: Any) -> tuple[float, float]:
        sharpe = float(trial.suggest_float("x", -1.0, 1.0))
        trial.set_user_attr("sharpe", sharpe)
        return sharpe, -sharpe

    recorder = TrialSharpeRecorder()
    study = optuna.create_study(
        directions=["maximize", "maximize"], sampler=optuna.samplers.RandomSampler(seed=0)
    )
    study.optimize(objective, n_trials=6, callbacks=[recorder])
    assert recorder.n_trials() == 6

    # Without the attribute there is no single value to fall back on.
    bare = TrialSharpeRecorder(attr="missing")
    study.optimize(objective, n_trials=2, callbacks=[bare])
    assert bare.n_trials() == 0


def test_user_story_pruned_trials_are_not_recorded_as_sharpe() -> None:
    """A pruned trial without the attribute does not add its last report."""

    def objective(trial: Any) -> float:
        x = float(trial.suggest_float("x", -1.0, 1.0))
        if trial.number % 2 == 1:
            trial.report(123.0, step=0)
            raise optuna.TrialPruned()
        return x

    recorder = TrialSharpeRecorder()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=6, callbacks=[recorder])
    assert recorder.n_trials() == 3
    assert 123.0 not in recorder.sharpes().tolist()


def test_user_story_recorder_in_a_fresh_interpreter(run_fresh: Callable[[str], None]) -> None:
    """A user imports the recorder in a new process and runs both a
    two-objective study and a study with pruned trials."""
    run_fresh("""\
        import optuna
        from purgedcv.optuna_integration import TrialSharpeRecorder

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def two_objectives(trial):
            sharpe = trial.suggest_float("x", -1.0, 1.0)
            trial.set_user_attr("sharpe", sharpe)
            return sharpe, -sharpe

        recorder = TrialSharpeRecorder()
        study = optuna.create_study(
            directions=["maximize", "maximize"], sampler=optuna.samplers.RandomSampler(seed=0)
        )
        study.optimize(two_objectives, n_trials=6, callbacks=[recorder])
        assert recorder.n_trials() == 6, recorder.n_trials()

        def pruned_every_other(trial):
            x = trial.suggest_float("x", -1.0, 1.0)
            if trial.number % 2 == 1:
                trial.report(123.0, step=0)
                raise optuna.TrialPruned()
            return x

        recorder = TrialSharpeRecorder()
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0)
        )
        study.optimize(pruned_every_other, n_trials=6, callbacks=[recorder])
        assert recorder.n_trials() == 3, recorder.n_trials()
        assert 123.0 not in recorder.sharpes().tolist()
        print("OK")
        """)
