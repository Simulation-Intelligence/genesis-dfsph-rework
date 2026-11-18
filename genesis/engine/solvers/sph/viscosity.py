import quadrants as qd

from .non_pressure_force import NonPressureForce


class Viscosity(NonPressureForce):
    """
    Base class of the viscosity forces, which differ by how they integrate the same viscous acceleration.

    The viscous acceleration of a fluid particle i is the sum over its neighbors j of `(v_i - v_j) . x_ij` times the
    weight of the pair, with v the velocities and x_ij the vector from j to i. A scene takes a single viscosity force.
    """

    def __init__(self):
        super().__init__()
        self._has_boundary_viscosity = False

    def build(self, solver):
        super().build(solver)
        self._has_boundary_viscosity = solver.has_boundary and any(
            entity.material.boundary_viscosity > 0.0 for entity in solver.entities
        )

    @qd.func
    def func_fluid_pair_weight(self, i, j, i_b):
        """
        Weight of the fluid neighbor j in the viscous acceleration of the fluid particle i.

        It uses the 2 * (d + 2) Laplacian approximation in 3D with a regularized denominator. The viscosity and the
        density are averaged over the pair, so that the forces of i on j and of j on i cancel out and the momentum is
        conserved across materials. The weight times the mass of i is the same for both particles of a pair, up to its
        sign, which makes the linear system of an implicit integration symmetric once scaled by the masses.
        """
        i_m_i = self._solver.particles_reordered[i, i_b].material
        i_m_j = self._solver.particles_reordered[j, i_b].material
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        rho_i = self._solver.particles_reordered[i, i_b].density_norm * self._solver.materials[i_m_i].rest_density
        rho_j = self._solver.particles_reordered[j, i_b].density_norm * self._solver.materials[i_m_j].rest_density
        viscosity_ij = 0.5 * (self._solver.materials[i_m_i].viscosity + self._solver.materials[i_m_j].viscosity)
        return (
            2.0
            * (3.0 + 2.0)
            * viscosity_ij
            * (2.0 * self._solver.materials[i_m_j].mass / (rho_i + rho_j))
            / (x_ij.norm_sqr() + 0.01 * self._solver.support_radius**2)
            * self._solver.cubic_kernel_derivative(x_ij)
        )

    @qd.func
    def func_boundary_pair_weight(self, i, j, i_b):
        """
        Weight of the boundary neighbor j in the viscous acceleration of the fluid particle i (Akinci et al. 2012).

        It is the weight of `func_fluid_pair_weight` with the boundary particle standing for a fluid particle of mass
        rho_0 * V_b, and the boundary viscosity of the material of i as viscosity.
        """
        i_m = self._solver.particles_reordered[i, i_b].material
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        return (
            2.0
            * (3.0 + 2.0)
            * self._solver.materials[i_m].boundary_viscosity
            * (
                self._solver.boundary_particles_reordered[j, i_b].volume
                / self._solver.particles_reordered[i, i_b].density_norm
            )
            / (x_ib.norm_sqr() + 0.01 * self._solver.support_radius**2)
            * self._solver.cubic_kernel_derivative(x_ib)
        )
