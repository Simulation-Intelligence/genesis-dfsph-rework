import quadrants as qd

import genesis as gs

from .viscosity import Viscosity


class ExplicitViscosity(Viscosity):
    """
    Viscosity integrated explicitly, from the velocities at the start of the substep.

    Its strength is set per material by `viscosity` between fluid particles and by `boundary_viscosity` against the
    rigid geoms. It costs no more than visiting the neighbors once, but it is only stable below a timestep that shrinks
    as the viscosity grows, so highly viscous fluids need many substeps. A scene with no viscosity force gets this one
    on its own when a material has a positive viscosity and the timestep is within that stability limit.
    """

    @staticmethod
    def compute_stable_dt(solver):
        """
        Largest timestep at which the explicit viscosity of the fluids of the solver is stable.

        Parameters
        ----------
        solver : SPHSolver
            The solver, whose entities and support radius set the limit.

        Returns
        -------
        stable_dt : float
            The stable timestep in seconds, infinite when no material is viscous.
        """
        viscosity_max = max(
            max(entity.material.viscosity_bound, entity.material.boundary_viscosity) for entity in solver.entities
        )
        return 0.01 * solver.support_radius**2 / viscosity_max if viscosity_max > 0.0 else float("inf")

    def build(self, solver):
        super().build(solver)
        self.has_boundary_pair = self._has_boundary_viscosity

        stable_dt = self.compute_stable_dt(solver)
        if solver.substep_dt > stable_dt:
            gs.logger.warning(
                f"Current timestep ({solver.substep_dt:.4g}) is larger than the stable timestep ({stable_dt:.4g}) of "
                "the explicit SPH viscosity. Please consider reducing the timestep or the liquid viscosity, increasing "
                "the particle size, or adding `gs.sph.ImplicitViscosity()` to the scene."
            )

    @qd.func
    def func_fluid_pair(self, i, j, ret: qd.template(), i_b):
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        v_ij = self._solver.particles_reordered[i, i_b].vel - self._solver.particles_reordered[j, i_b].vel
        ret.acc += v_ij.dot(x_ij) * self.func_fluid_pair_weight(i, j, i_b)

    @qd.func
    def func_boundary_pair(self, i, j, ret: qd.template(), i_b):
        i_m = self._solver.particles_reordered[i, i_b].material
        if self._solver.materials[i_m].boundary_viscosity > 0.0:
            x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
            v_ib = self._solver.particles_reordered[i, i_b].vel - self._solver.boundary_particles_reordered[j, i_b].vel
            acc = v_ib.dot(x_ib) * self.func_boundary_pair_weight(i, j, i_b)
            ret.acc += acc
            # The link receives the opposite force.
            if qd.static(self._solver.has_movable_boundary):
                self._solver._func_add_boundary_force(i, j, i_b, acc)
