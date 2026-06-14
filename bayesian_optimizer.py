"""Байесовская оптимизация гиперпараметров N-BEATS через scikit-optimize."""

import numpy as np
import logging
from skopt import gp_minimize
from skopt.space import Integer, Real

logger = logging.getLogger("nbeats")


class BayesianOptimizer:
    """
    Обертка вокруг skopt.gp_minimize для подбора гиперпараметров N-BEATS.
    """

    def __init__(
        self,
        *,
        n_init: int = 8,
        n_iter: int = 15,
        random_state: int = 42,
    ):
        self.n_init = n_init
        self.n_iter = n_iter
        self.random_state = random_state

    @property
    def space(self):
        """Пространство поиска гиперпараметров N-BEATS."""
        return [
            Integer(48, 120, name="input_chunk_length"),
            Integer(6, 24, name="output_chunk_length"),
            Integer(2, 4, name="num_stacks"),
            Integer(1, 3, name="num_blocks"),
            Integer(64, 256, name="layer_widths"),
            Real(1e-4, 1e-2, prior="log-uniform", name="lr"),
            Integer(16, 64, name="batch_size"),
        ]

    def optimize(self, objective_func) -> tuple[dict, float]:
        """
        Запускает БО.

        Args:
            objective_func: callable(params_dict) -> float (MAE, минимизируем).

        Returns:
            best_params (dict), best_mae (float)
        """
        self._call_count = 0

        def _wrapped(params):
            self._call_count += 1
            if self._call_count <= self.n_init:
                step_type = "BO_INIT"
                progress = f"[{self._call_count}/{self.n_init}]"
            else:
                step_type = "BO_ITER"
                iter_num = self._call_count - self.n_init
                progress = f"[{iter_num}/{self.n_iter}]"
            logger.info(f"BO: {step_type} {progress}")
            kwargs = {
                "input_chunk_length": int(params[0]),
                "output_chunk_length": int(params[1]),
                "num_stacks": int(params[2]),
                "num_blocks": int(params[3]),
                "layer_widths": int(params[4]),
                "lr": float(params[5]),
                "batch_size": int(params[6]),
            }
            mae_val = objective_func(**kwargs)
            return mae_val

        logger.info(f"BO: начало ({self.n_init} случайных + {self.n_iter} итераций)")

        result = gp_minimize(
            _wrapped,
            self.space,
            n_calls=self.n_init + self.n_iter,
            n_random_starts=self.n_init,
            random_state=self.random_state,
            verbose=False,
        )

        best_params = {
            "input_chunk_length": int(result.x[0]),
            "output_chunk_length": int(result.x[1]),
            "num_stacks": int(result.x[2]),
            "num_blocks": int(result.x[3]),
            "layer_widths": int(result.x[4]),
            "lr": float(result.x[5]),
            "batch_size": int(result.x[6]),
        }
        best_mae = result.fun

        logger.info(f"BO: лучший MAE = {best_mae:.6f}")
        return best_params, best_mae
