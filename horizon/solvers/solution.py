"""The result of a solve: status, statistics and trajectories by name."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Solution:
    """Truthy when the solver converged, so ``if solver.solve():`` still works.

    ``solution["q"]`` is the trajectory of variable ``q`` (one column per
    node); ``history`` holds the solver's per-iteration records.
    """
    success: bool
    status: str
    iterations: int
    time: float
    cost: float
    constraint_violation: float
    defect_norm: float
    bound_violation: float
    variables: Dict[str, np.ndarray] = field(repr=False)
    history: List = field(default_factory=list, repr=False)
    dt: Optional[float] = None  # interval duration, when constant

    def __bool__(self):
        return self.success

    def __getitem__(self, name):
        return self.variables[name]

    def __contains__(self, name):
        return name in self.variables

    def __str__(self):
        return (f"{self.status}: {self.iterations} iterations, {1e3*self.time:.1f} ms, "
                f"cost {self.cost:.6g}, constraint violation {self.constraint_violation:.2e}, "
                f"defect {self.defect_norm:.2e}, bound violation {self.bound_violation:.2e}")
