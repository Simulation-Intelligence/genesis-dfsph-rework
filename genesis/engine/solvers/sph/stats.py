import dataclasses


@dataclasses.dataclass
class SPHSolveStats:
    """
    Statistics of one iterative solve of the SPH solver over the last simulation step.

    Parameters
    ----------
    n_iters : int
        Number of iterations, summed over the substeps of the step.
    error : float
        Error left at the end of the last substep, for the worst environment, in the unit of the tolerance of the solve.
    time : float
        Wall time in seconds, summed over the substeps of the step.
    """

    n_iters: int = 0
    error: float = 0.0
    time: float = 0.0

    def clear(self):
        self.n_iters = 0
        self.error = 0.0
        self.time = 0.0


@dataclasses.dataclass
class SPHSolverStats:
    """
    Statistics of the SPH solver over the last simulation step.

    All times are wall times in seconds, summed over the substeps of the step.

    Parameters
    ----------
    divergence : SPHSolveStats
        Statistics of the divergence solve, which stay at zero when the divergence solver is skipped.
    density : SPHSolveStats
        Statistics of the density solve.
    time_neighbor_search : float
        Time spent building the spatial hash grid of the fluid particles, sorting them by grid cell, and listing the
        neighbors of each one.
    time_boundary : float
        Time spent on the boundary particles of the rigid geoms: moving them with their links, building their spatial
        hash grid, and applying the forces of the fluid to the links.
    time_density : float
        Time spent computing the density of the fluid particles and the factors of the pressure solves.
    time_non_pressure : float
        Time spent on the non-pressure forces (gravity, viscosity, surface tension, micro-rotation, force fields).
    time_advection : float
        Time spent moving the fluid particles and restoring their original order.
    """

    divergence: SPHSolveStats = dataclasses.field(default_factory=SPHSolveStats)
    density: SPHSolveStats = dataclasses.field(default_factory=SPHSolveStats)
    time_neighbor_search: float = 0.0
    time_boundary: float = 0.0
    time_density: float = 0.0
    time_non_pressure: float = 0.0
    time_advection: float = 0.0

    @property
    def time_total(self):
        """
        Time spent in the SPH solver, which is the sum of the times of its solves and of its other phases.
        """
        return (
            self.divergence.time
            + self.density.time
            + self.time_neighbor_search
            + self.time_boundary
            + self.time_density
            + self.time_non_pressure
            + self.time_advection
        )

    def clear(self):
        self.divergence.clear()
        self.density.clear()
        self.time_neighbor_search = 0.0
        self.time_boundary = 0.0
        self.time_density = 0.0
        self.time_non_pressure = 0.0
        self.time_advection = 0.0
