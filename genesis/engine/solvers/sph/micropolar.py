import quadrants as qd

import genesis as gs

from .non_pressure_force import NonPressureForce


class Micropolar(NonPressureForce):
    """
    Micro-rotation of the fluid particles (Bender et al. 2017, "Turbulent Micropolar SPH Fluids with Foam").

    It restores the small-scale vortices that particle-based fluids damp out, yielding livelier splashes and swirls,
    but it adds turbulent motion to slow, laminar flows. Its strength is set per material by `vorticity`,
    `angular_viscosity` and `microinertia`.
    """

    @property
    def particle_fields(self):
        return dict(angular_vel=gs.qd_vec3, angular_acc=gs.qd_vec3)

    @qd.func
    def func_fluid_pair(self, i, j, ret: qd.template(), i_b):
        i_m_i = self._solver.particles_reordered[i, i_b].material
        i_m_j = self._solver.particles_reordered[j, i_b].material
        # The micro-rotation field only couples particles of the same material.
        if i_m_i == i_m_j:
            mass_j = self._solver.materials[i_m_j].mass
            rho_i = self._solver.particles_reordered[i, i_b].density_norm * self._solver.materials[i_m_i].rest_density
            rho_j = self._solver.particles_reordered[j, i_b].density_norm * self._solver.materials[i_m_j].rest_density
            vorticity = self._solver.materials[i_m_i].vorticity
            inverse_microinertia = self._solver.materials[i_m_i].inverse_microinertia

            x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
            omega_ij = (
                self._solver.particles_reordered[i, i_b].angular_vel
                - self._solver.particles_reordered[j, i_b].angular_vel
            )
            vel_ij = self._solver.particles_reordered[i, i_b].vel - self._solver.particles_reordered[j, i_b].vel
            grad_W = self._solver.cubic_kernel_derivative(x_ij)

            # Smoothing of the micro-rotation field between neighbors (XSPH-like angular viscosity).
            ret.angular_acc -= (
                inverse_microinertia
                * self._solver.materials[i_m_i].angular_viscosity
                / self._solver.substep_dt
                * (mass_j / rho_j)
                * omega_ij
                * self._solver.cubic_kernel(x_ij.norm())
            )
            # Exchange between the curl of the velocity field and the micro-rotation field.
            ret.acc += vorticity / rho_i * mass_j * omega_ij.cross(grad_W)
            ret.angular_acc += vorticity / rho_i * inverse_microinertia * mass_j * vel_ij.cross(grad_W)

    @qd.func
    def func_particle(self, i, ret: qd.template(), i_b):
        # Decay of the micro-rotation towards zero, which balances the vorticity injected by the flow.
        i_m = self._solver.particles_reordered[i, i_b].material
        ret.angular_acc -= (
            2.0
            * self._solver.materials[i_m].inverse_microinertia
            * self._solver.materials[i_m].vorticity
            * self._solver.particles_reordered[i, i_b].angular_vel
        )
        self._solver.particles_reordered[i, i_b].angular_acc = ret.angular_acc

    @qd.func
    def func_integrate(self, i, i_b):
        self._solver.particles_reordered[i, i_b].angular_vel += (
            self._solver.substep_dt * self._solver.particles_reordered[i, i_b].angular_acc
        )
