import quadrants as qd

import genesis as gs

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
        self._is_non_newtonian = False

    def build(self, solver):
        super().build(solver)
        self._has_boundary_viscosity = solver.has_boundary and any(
            entity.material.boundary_viscosity > 0.0 for entity in solver.entities
        )
        # Whether the viscosity of some material depends on its shear rate, in which case every particle carries the
        # viscosity it has at the start of the substep.
        self._is_non_newtonian = any(entity.material.is_non_newtonian for entity in solver.entities)

    @property
    def particle_fields(self):
        if self._is_non_newtonian:
            return dict(eff_viscosity=gs.qd_float)
        return {}

    @qd.func
    def _task_compute_velocity_gradient(self, i, j, ret: qd.template(), i_b):
        i_m = self._solver.particles_reordered[j, i_b].material
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        v_ji = self._solver.particles_reordered[j, i_b].vel - self._solver.particles_reordered[i, i_b].vel
        ret += self._solver.materials[i_m].rest_volume * v_ji.outer_product(self._solver.cubic_kernel_derivative(x_ij))

    @qd.func
    def _task_compute_boundary_velocity_gradient(self, i, j, ret: qd.template(), i_b):
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        v_bi = self._solver.boundary_particles_reordered[j, i_b].vel - self._solver.particles_reordered[i, i_b].vel
        ret += self._solver.boundary_particles_reordered[j, i_b].volume * v_bi.outer_product(
            self._solver.cubic_kernel_derivative(x_ib)
        )

    @qd.kernel
    def _kernel_compute_eff_viscosity(self):
        """
        Set the viscosity of every particle from its shear rate, following the Herschel-Bulkley model.

        The shear rate comes from the velocities at the start of the substep. The viscosity diverges as a liquid with
        a yield stress comes to rest, so it is capped (bi-viscosity regularization).
        """
        for i_p, i_b in qd.ndrange(self._solver._n_particles, self._solver._B):
            if self._solver.particles_reordered[i_p, i_b].active:
                i_m = self._solver.particles_reordered[i_p, i_b].material
                viscosity = self._solver.materials[i_m].viscosity
                yield_stress = self._solver.materials[i_m].yield_stress
                flow_index = self._solver.materials[i_m].flow_index
                if yield_stress > 0.0 or flow_index != 1.0:
                    grad_v = qd.Matrix.zero(gs.qd_float, 3, 3)
                    self._solver.func_for_all_neighbors(i_p, grad_v, self._task_compute_velocity_gradient, i_b)
                    if qd.static(self._has_boundary_viscosity):
                        # The liquid sticks to the geoms, which shear it as much as its own neighbors do.
                        self._solver.func_for_all_boundary_neighbors(
                            i_p, grad_v, self._task_compute_boundary_velocity_gradient, i_b
                        )
                    grad_v = grad_v / qd.max(self._solver.particles_reordered[i_p, i_b].density_norm, 0.1)
                    strain_rate = 0.5 * (grad_v + grad_v.transpose())
                    shear_rate = qd.sqrt(2.0 * (strain_rate * strain_rate).sum())
                    viscosity_max = self._solver.materials[i_m].viscosity_max
                    # Below this shear rate the yield term alone exceeds the cap.
                    shear_rate_min = yield_stress / (self._solver.materials[i_m].rest_density * viscosity_max)
                    if shear_rate <= qd.max(shear_rate_min, 1e-6):
                        viscosity = viscosity_max
                    else:
                        viscosity = qd.min(
                            yield_stress / (self._solver.materials[i_m].rest_density * shear_rate)
                            + viscosity * qd.pow(shear_rate, flow_index - 1.0),
                            viscosity_max,
                        )
                self._solver.particles_reordered[i_p, i_b].eff_viscosity = viscosity

    def prepare(self):
        if self._is_non_newtonian:
            self._kernel_compute_eff_viscosity()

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
        if qd.static(self._is_non_newtonian):
            viscosity_ij = 0.5 * (
                self._solver.particles_reordered[i, i_b].eff_viscosity
                + self._solver.particles_reordered[j, i_b].eff_viscosity
            )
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
