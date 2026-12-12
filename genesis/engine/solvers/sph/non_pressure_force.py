import quadrants as qd

from genesis.repr_base import RBC


@qd.data_oriented
class NonPressureForce(RBC):
    """
    Base class of the non-pressure forces of the SPH solver, such as viscosity or surface tension.

    A force is added to a scene with `scene.add_sph_force`. Once per substep, the solver visits every fluid particle
    and its neighbors, lets each force add its contribution to the acceleration of the particle, runs the solve of each
    force, then integrates the accelerations into the velocities. A subclass overrides the hooks it needs and leaves
    the others alone. The hooks read the particles through `self.solver` (`particles_reordered`, `materials`,
    `boundary_particles_reordered` and the smoothing kernels), which are developer API of the solver. A force with a
    pass of its own visits the neighbors through `solver.func_for_all_neighbors` and
    `solver.func_for_all_boundary_neighbors`.
    """

    # Whether `func_boundary_pair` contributes, which decides whether the solver visits the boundary neighbors at all.
    has_boundary_pair = False

    def __init__(self):
        self._solver = None

    def build(self, solver):
        """
        Bind the force to its solver and allocate its own fields.

        The solver calls it once, before allocating its particles, when the entities and the number of environments
        are known.

        Parameters
        ----------
        solver : SPHSolver
            The solver the force belongs to.
        """
        self._solver = solver

    @property
    def particle_fields(self):
        """
        Members the force adds to the state of every fluid particle, by name, with their quadrants type.

        They follow their particle through the spatial sorting of every substep, as `solver.particles_reordered` in
        the hooks.
        """
        return {}

    @qd.func
    def func_fluid_pair(self, i, j, ret: qd.template(), i_b):
        """
        Add the contribution of the fluid neighbor j to the accelerations `ret` of the fluid particle i.

        Both indices refer to `solver.particles_reordered`, in the environment i_b. `ret.acc` is the acceleration of
        the particle and `ret.angular_acc` the acceleration of its micro-rotation.
        """
        pass

    @qd.func
    def func_boundary_pair(self, i, j, ret: qd.template(), i_b):
        """
        Add the contribution of the boundary neighbor j to the accelerations `ret` of the fluid particle i.

        The index j refers to `solver.boundary_particles_reordered`. It is only called when `has_boundary_pair` is set.
        """
        pass

    @qd.func
    def func_particle(self, i, ret: qd.template(), i_b):
        """
        Add the contribution to the accelerations `ret` of the fluid particle i that involves no neighbor.

        It runs after all the neighbors were visited, so it is also where a force stores what it accumulated.
        """
        pass

    @qd.func
    def func_integrate(self, i, i_b):
        """
        Integrate the state that the force adds to the fluid particle i over one substep.

        It runs once the accelerations of all the particles are known, while the solver integrates the velocities.
        """
        pass

    def prepare(self):
        """
        Compute what the force needs from the state at the start of the substep, before any acceleration is added.

        The densities and the neighbors of the particles are up to date when it runs.
        """
        pass

    def solve(self):
        """
        Run the solve of the force, between the accumulation of the accelerations and their integration.

        A force with a linear system of its own solves it here, from the velocities at the start of the substep, and
        adds the resulting acceleration to `solver.particles_reordered.acc`.
        """
        pass

    def correct(self):
        """
        Correct the velocities of the fluid particles once the pressure solves of the substep are done.

        A force bounded by what brings a velocity to zero applies it here, to `solver.particles_reordered.vel`, since
        the pressure solves would otherwise set the particles it holds back in motion again.
        """
        pass

    @property
    def stats(self):
        """
        Statistics of the force over the last simulation step, in a structure of its own, or None if it records none.

        A force only records statistics when `is_recording_stats` holds, since measuring them slows the simulation.
        """
        return None

    def clear_stats(self):
        """
        Reset the statistics of the force. The solver calls it at the start of every step that records statistics.
        """
        pass

    @property
    def solver(self):
        """
        The solver the force belongs to, or None before the scene is built.
        """
        return self._solver

    @property
    def is_recording_stats(self):
        """
        Whether the solver records statistics (see the SPH option `record_solver_stats`).
        """
        return self._solver.is_recording_stats
