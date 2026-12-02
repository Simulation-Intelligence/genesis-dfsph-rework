import quadrants as qd

from .non_pressure_force import NonPressureForce


class Cohesion(NonPressureForce):
    """
    Attraction between neighboring fluid particles, which keeps the fluid from scattering into isolated particles.

    Its strength is set per material by `cohesion`. It shares the neighbors of the pressure solve, so it adds almost
    nothing to the cost of a substep. The solver adds this force on its own when a material has a positive cohesion.
    See `SurfaceTension` for the surface tension in physical units.
    """

    @qd.func
    def func_fluid_pair(self, i, j, ret: qd.template(), i_b):
        i_m_i = self._solver.particles_reordered[i, i_b].material
        i_m_j = self._solver.particles_reordered[j, i_b].material
        mass_i = self._solver.materials[i_m_i].mass
        mass_j = self._solver.materials[i_m_j].mass
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos

        # The kernel is evaluated no closer than one particle size so that the attraction vanishes as particles touch
        # instead of peaking at the kernel center.
        effective_dist = qd.max(x_ij.norm(), self._solver.particle_size)
        ret.acc -= (
            self._solver.materials[i_m_i].cohesion / mass_i * mass_j * x_ij * self._solver.cubic_kernel(effective_dist)
        )
