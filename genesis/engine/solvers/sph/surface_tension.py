import math

import numpy as np

import quadrants as qd

import genesis as gs

from .non_pressure_force import NonPressureForce


class SurfaceTension(NonPressureForce):
    """
    Surface tension and wetting of the fluid, from the energy of its interfaces (Probst and Teschner 2024).

    Every particle near an interface carries an area of it, estimated from the fraction of its neighborhood that the
    fluid and the rigid geoms leave empty. The force is minus the gradient of the energy of these areas, each weighted
    by its energy per unit area: `surface_tension` for the interface of a liquid with the air and `boundary_tension`
    for its interface with a rigid geom, and `coup_vapor_tension` and `coup_liquid_tension` of the rigid material for
    the interface of a geom with the air and with the liquid. The pressure inside a drop follows its curvature, and a
    drop on a geom takes the contact angle that these energies set. The solver adds this force on its own when a
    material has a positive surface tension.

    A geom also holds back the edge of the liquid lying on it, with up to `coup_pinning_tension` of its rigid material
    per unit length. The edge only moves once the pull of the interfaces on it exceeds this force, which amounts to the
    contact angle leaving the range between a receding and an advancing angle (the contact angle hysteresis model of
    Dupont and Legendre 2010).

    The force is integrated explicitly, so it is only stable below a timestep that shrinks with the particle size
    (see `compute_stable_dt`).
    """

    # Radius of the neighborhood that estimates the interface areas, over the support radius of the solver. It has to
    # exceed 1 for a particle at the surface to tell its neighborhood from the one of a particle inside the fluid.
    SUPPORT_RADIUS_RATIO = 1.5
    # Smoothing of the clamp that keeps the interface areas positive, which cancels the noise of the estimate inside
    # the fluid. Lower values let that noise pull particles together, higher values weaken the force at the surface.
    SMOOTHING = 0.05
    # Factor on the rest area of a flat interface over evenly spaced particles (see `build`). At 1, a puddle rests at
    # the thickness its surface tension and contact angle set, `2 * sqrt(gamma / (rho * g)) * sin(angle / 2)`. The
    # outermost layer of the fluid packs denser than the bulk, which leaves less of its neighborhood empty, and a
    # free drop then oscillates about 20% slower than its surface tension makes it (Rayleigh). A higher factor
    # speeds the drop up, but a puddle then rests as thick as with that many times the surface tension.
    REST_AREA_SCALE = 1.0

    @staticmethod
    def compute_stable_dt(solver):
        """
        Largest timestep at which the explicit integration of the surface tension is stable.

        It is the time a capillary wave takes to cross a particle, for the material that makes it the fastest.

        Parameters
        ----------
        solver : SPHSolver
            The solver whose entities and particle size set the limit.

        Returns
        -------
        stable_dt : float
            The stable timestep in seconds, infinite when no material has a surface tension.
        """
        stable_dt = math.inf
        for entity in solver.entities:
            surface_tension = entity.material.surface_tension
            if surface_tension is not None and surface_tension > 0.0:
                wave_dt = math.sqrt(
                    entity.material.rest_density * solver.particle_size**3 / (2.0 * math.pi * surface_tension)
                )
                stable_dt = min(stable_dt, wave_dt)
        return stable_dt

    def build(self, solver):
        super().build(solver)

        self._has_pinning = False
        self._support_radius = self.SUPPORT_RADIUS_RATIO * solver.support_radius
        self._n_cells = math.ceil(self._support_radius / solver.hash_grid_cell_size)

        # Fraction of the kernel beyond a plane, against the distance to the plane over the support radius.
        dists = np.linspace(0.0, 1.0, 2001)
        dists_2, dists_3 = dists**2, dists**3
        plane_integrals = 16.0 * np.where(
            dists <= 0.5,
            0.0875 - (1.2 * dists_3 * dists_2 - 1.5 * dists_2**2 + 0.5 * dists_2),
            0.1 - (dists_2 - 2.0 * dists_3 + 1.5 * dists_2**2 - 0.4 * dists_3 * dists_2),
        )
        steps = 0.5 * (plane_integrals[1:] + plane_integrals[:-1]) * np.diff(dists)
        fractions_beyond = np.concatenate((np.cumsum(steps[::-1])[::-1], (0.0,)))

        # Area of interface of a particle whose neighborhood is empty. A flat interface leaves empty the fraction of
        # the neighborhood of a particle that lies beyond it, and the areas of the particles below a unit area of it
        # must add up to that area, which sets the rest area.
        areas = -self.SMOOTHING + np.sqrt(fractions_beyond**2 + self.SMOOTHING**2)
        area_integral = (0.5 * (areas[1:] + areas[:-1]) * np.diff(dists)).sum()
        self._rest_area = self.REST_AREA_SCALE * solver.particle_volume / (self._support_radius * area_integral)

        # Fraction of the neighborhood of a boundary particle that its geom fills. The boundary particles lie one
        # boundary offset below the surface of the geom, taken as flat. The margin keeps a boundary particle covered
        # by fluid clear of the smoothing of the clamp, whatever the packing of the fluid above it.
        offset = min(solver.boundary_offset / self._support_radius, 1.0)
        self._solid_fraction = 1.0 - np.interp(offset, dists, fractions_beyond) + 2.0 * self.SMOOTHING

        # Derivative of the area of the interfaces of every fluid particle wrt the empty fraction of its neighborhood,
        # for the interface with the air and with the rigid geoms.
        shape = (solver.n_particles, solver._B)
        self.vapor_weight = qd.field(gs.qd_float, shape=shape)
        self.boundary_weight = qd.field(gs.qd_float, shape=shape)
        if solver.has_boundary:
            # The same for every boundary particle and its interface with the air and with the liquid, with the
            # fraction of its neighborhood that the fluid fills. They follow the reordered boundary particles.
            shape = (solver.n_boundary_particles, solver._B)
            self.boundary_fluid_fraction = qd.field(gs.qd_float, shape=shape)
            self.boundary_vapor_weight = qd.field(gs.qd_float, shape=shape)
            self.boundary_liquid_weight = qd.field(gs.qd_float, shape=shape)

            rigid_solver = solver.sim.rigid_solver
            links_vapor_tension = np.zeros(rigid_solver.n_links, dtype=gs.np_float)
            links_liquid_tension = np.zeros(rigid_solver.n_links, dtype=gs.np_float)
            links_pinning_tension = np.zeros(rigid_solver.n_links, dtype=gs.np_float)
            for entity in rigid_solver.entities:
                for link in entity.links:
                    links_vapor_tension[link.idx] = entity.material.coup_vapor_tension
                    links_liquid_tension[link.idx] = entity.material.coup_liquid_tension
                    links_pinning_tension[link.idx] = entity.material.coup_pinning_tension
            self.links_vapor_tension = qd.field(gs.qd_float, shape=(rigid_solver.n_links,))
            self.links_liquid_tension = qd.field(gs.qd_float, shape=(rigid_solver.n_links,))
            self.links_vapor_tension.from_numpy(links_vapor_tension)
            self.links_liquid_tension.from_numpy(links_liquid_tension)

            self._has_pinning = (links_pinning_tension > 0.0).any()
            if self._has_pinning:
                self.links_pinning_tension = qd.field(gs.qd_float, shape=(rigid_solver.n_links,))
                self.links_pinning_tension.from_numpy(links_pinning_tension)
                # Largest accelerations with which the boundary holds back every fluid particle, along and across the
                # surface of the geom (see _task_compute_boundary_acc), with the velocity and the filled fraction of
                # the neighborhood of the boundary around the particle.
                shape = (solver.n_particles, solver._B)
                self.pinning_tangent_acc = qd.Vector.field(3, gs.qd_float, shape=shape)
                self.pinning_normal_acc = qd.Vector.field(3, gs.qd_float, shape=shape)
                self.boundary_vel = qd.Vector.field(3, gs.qd_float, shape=shape)
                self.boundary_fraction = qd.field(gs.qd_float, shape=shape)

    @qd.func
    def _task_compute_fluid_fraction(self, i, j, ret: qd.template(), i_b):
        i_m = self._solver.particles_reordered[j, i_b].material
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        ret.fluid += self._solver.materials[i_m].rest_volume * self._solver.func_cubic_kernel(
            x_ij.norm(), self._support_radius
        )

    @qd.func
    def _task_compute_boundary_fraction(self, i, j, ret: qd.template(), i_b):
        i_m = self._solver.particles_reordered[i, i_b].material
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        w = self._solver.func_cubic_kernel(x_ib.norm(), self._support_radius)
        ret.boundary += self._solver.boundary_particles_reordered[j, i_b].volume * w
        self.boundary_fluid_fraction[j, i_b] += self._solver.materials[i_m].rest_volume * w

    @qd.kernel
    def _kernel_compute_interfaces(self):
        """
        Estimate how much every fluid and boundary particle belongs to each interface.
        """
        if qd.static(self._solver.has_boundary):
            for i_bp, i_b in qd.ndrange(self.boundary_fluid_fraction.shape[0], self.boundary_fluid_fraction.shape[1]):
                self.boundary_fluid_fraction[i_bp, i_b] = 0.0

        for i_p, i_b in qd.ndrange(self.vapor_weight.shape[0], self.vapor_weight.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                i_m = self._solver.particles_reordered[i_p, i_b].material
                ret = qd.Struct(
                    fluid=self._solver.materials[i_m].rest_volume
                    * self._solver.func_cubic_kernel(0.0, self._support_radius),
                    boundary=gs.qd_float(0.0),
                )
                self._solver.sh.for_all_neighbors_of_pos_in_cells(
                    i_p,
                    self._solver.particles_reordered[i_p, i_b].pos,
                    i_p,
                    self._solver.particles_reordered.pos,
                    self._support_radius,
                    ret,
                    self._task_compute_fluid_fraction,
                    i_b,
                    n_cells=self._n_cells,
                )
                if qd.static(self._solver.has_boundary):
                    self._solver.sh_boundary.for_all_neighbors_of_pos_in_cells(
                        i_p,
                        self._solver.particles_reordered[i_p, i_b].pos,
                        -1,
                        self._solver.boundary_particles_reordered.pos,
                        self._support_radius,
                        ret,
                        self._task_compute_boundary_fraction,
                        i_b,
                        n_cells=self._n_cells,
                    )

                vapor_fraction = 1.0 - ret.fluid - ret.boundary
                self.vapor_weight[i_p, i_b] = qd.max(vapor_fraction, 0.0) / qd.sqrt(
                    vapor_fraction**2 + self.SMOOTHING**2
                )
                self.boundary_weight[i_p, i_b] = ret.boundary / qd.sqrt(ret.boundary**2 + self.SMOOTHING**2)

        if qd.static(self._solver.has_boundary):
            for i_bp, i_b in qd.ndrange(self.boundary_fluid_fraction.shape[0], self.boundary_fluid_fraction.shape[1]):
                if self._solver.boundary_particles[i_bp, i_b].active:
                    i_r = self._solver.boundary_particles[i_bp, i_b].reordered_idx
                    fluid_fraction = self.boundary_fluid_fraction[i_r, i_b]
                    vapor_fraction = 1.0 - fluid_fraction - self._solid_fraction
                    self.boundary_vapor_weight[i_r, i_b] = qd.max(vapor_fraction, 0.0) / qd.sqrt(
                        vapor_fraction**2 + self.SMOOTHING**2
                    )
                    self.boundary_liquid_weight[i_r, i_b] = fluid_fraction / qd.sqrt(
                        fluid_fraction**2 + self.SMOOTHING**2
                    )

    @qd.func
    def _task_compute_fluid_acc(self, i, j, ret: qd.template(), i_b):
        i_m_i = self._solver.particles_reordered[i, i_b].material
        i_m_j = self._solver.particles_reordered[j, i_b].material
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        # Both particles lose interface with the air as they come closer.
        energy_rate = (
            self._solver.materials[i_m_j].rest_volume
            * self._solver.materials[i_m_i].surface_tension
            * self.vapor_weight[i, i_b]
            + self._solver.materials[i_m_i].rest_volume
            * self._solver.materials[i_m_j].surface_tension
            * self.vapor_weight[j, i_b]
        )
        ret += (
            self._rest_area
            / self._solver.materials[i_m_i].mass
            * energy_rate
            * self._solver.func_cubic_kernel_derivative(x_ij, self._support_radius)
        )

    @qd.func
    def _task_compute_boundary_acc(self, i, j, ret: qd.template(), i_b):
        i_m = self._solver.particles_reordered[i, i_b].material
        i_l = self._solver.boundary_particles_reordered[j, i_b].link_idx
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        # As they come closer, the fluid particle and the geom lose interface with the air, and gain interface with
        # each other.
        energy_rate = self._solver.boundary_particles_reordered[j, i_b].volume * (
            self._solver.materials[i_m].surface_tension * self.vapor_weight[i, i_b]
            - self._solver.materials[i_m].boundary_tension * self.boundary_weight[i, i_b]
        ) + self._solver.materials[i_m].rest_volume * (
            self.links_vapor_tension[i_l] * self.boundary_vapor_weight[j, i_b]
            - self.links_liquid_tension[i_l] * self.boundary_liquid_weight[j, i_b]
        )
        grad = self._solver.func_cubic_kernel_derivative(x_ib, self._support_radius)
        acc = self._rest_area / self._solver.materials[i_m].mass * energy_rate * grad
        ret.acc += acc
        if qd.static(self._solver.has_movable_boundary):
            self._solver._func_add_boundary_force(i, j, i_b, acc)
        if qd.static(self._has_pinning):
            # The pinning is bounded by the pull of an energy of the dry surface equal to the pinning tension, which
            # adds up to that tension per unit length of the edge of the liquid and points where the particle covers
            # the most dry surface.
            V_b = self._solver.boundary_particles_reordered[j, i_b].volume
            weight = V_b * self._solver.func_cubic_kernel(x_ib.norm(), self._support_radius)
            ret.pinning_acc += (
                self._rest_area
                / self._solver.materials[i_m].mass
                * self._solver.materials[i_m].rest_volume
                * self.links_pinning_tension[i_l]
                * self.boundary_vapor_weight[j, i_b]
                * grad
            )
            ret.grad += V_b * grad
            ret.weight += weight
            ret.vel += weight * self._solver.boundary_particles_reordered[j, i_b].vel

    @qd.kernel
    def _kernel_compute_acc(self):
        """
        Add the acceleration that lowers the energy of the interfaces to the non-pressure accelerations.
        """
        for i_p, i_b in qd.ndrange(self.vapor_weight.shape[0], self.vapor_weight.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                if not self._solver.particles_reordered[i_p, i_b].kinematic:
                    acc = qd.Vector.zero(gs.qd_float, 3)
                    self._solver.sh.for_all_neighbors_of_pos_in_cells(
                        i_p,
                        self._solver.particles_reordered[i_p, i_b].pos,
                        i_p,
                        self._solver.particles_reordered.pos,
                        self._support_radius,
                        acc,
                        self._task_compute_fluid_acc,
                        i_b,
                        n_cells=self._n_cells,
                    )
                    if qd.static(self._solver.has_boundary):
                        ret = qd.Struct(
                            acc=qd.Vector.zero(gs.qd_float, 3),
                            pinning_acc=qd.Vector.zero(gs.qd_float, 3),
                            grad=qd.Vector.zero(gs.qd_float, 3),
                            weight=gs.qd_float(0.0),
                            vel=qd.Vector.zero(gs.qd_float, 3),
                        )
                        self._solver.sh_boundary.for_all_neighbors_of_pos_in_cells(
                            i_p,
                            self._solver.particles_reordered[i_p, i_b].pos,
                            -1,
                            self._solver.boundary_particles_reordered.pos,
                            self._support_radius,
                            ret,
                            self._task_compute_boundary_acc,
                            i_b,
                            n_cells=self._n_cells,
                        )
                        acc += ret.acc
                        if qd.static(self._has_pinning):
                            # A particle advances the edge by sliding along the geom or by landing ahead of it. The
                            # pull is split to bound each motion on its own: the pull of a particle at the edge mostly
                            # points into the geom, which would leave its sliding free.
                            self.pinning_tangent_acc[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
                            self.pinning_normal_acc[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
                            grad_norm = ret.grad.norm()
                            if grad_norm > gs.EPS and ret.weight > gs.EPS:
                                normal = ret.grad / grad_norm
                                normal_acc = ret.pinning_acc.dot(normal) * normal
                                self.pinning_normal_acc[i_p, i_b] = normal_acc
                                self.pinning_tangent_acc[i_p, i_b] = ret.pinning_acc - normal_acc
                                self.boundary_vel[i_p, i_b] = ret.vel / ret.weight
                                self.boundary_fraction[i_p, i_b] = ret.weight
                    self._solver.particles_reordered[i_p, i_b].acc += acc

    @qd.func
    def _task_apply_pinning_reaction(self, i, j, ret: qd.template(), i_b):
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        weight = self._solver.boundary_particles_reordered[j, i_b].volume * self._solver.func_cubic_kernel(
            x_ib.norm(), self._support_radius
        )
        self._solver._func_add_boundary_force(i, j, i_b, weight * ret)

    @qd.kernel
    def _kernel_apply_pinning(self):
        """
        Hold back the fluid particles at the edge of the liquid lying on a geom.

        The pinning opposes the velocity of a particle relative to the geom, along each direction in which the particle
        moves the edge. It is bounded by the pinning acceleration of the particle and by what brings that velocity to
        zero within the substep, so that the edge stays still until the other forces exceed the bound.
        """
        for i_p, i_b in qd.ndrange(self.pinning_tangent_acc.shape[0], self.pinning_tangent_acc.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                if not self._solver.particles_reordered[i_p, i_b].kinematic:
                    vel_rel = self._solver.particles_reordered[i_p, i_b].vel - self.boundary_vel[i_p, i_b]
                    acc = qd.Vector.zero(gs.qd_float, 3)
                    for pinning_acc in qd.static((self.pinning_tangent_acc, self.pinning_normal_acc)):
                        acc_max = pinning_acc[i_p, i_b].norm()
                        if acc_max > gs.EPS:
                            direction = pinning_acc[i_p, i_b] / acc_max
                            acc_stop = -vel_rel.dot(direction) / self._solver.substep_dt
                            acc += qd.math.clamp(acc_stop, -acc_max, acc_max) * direction
                    self._solver.particles_reordered[i_p, i_b].vel += self._solver.substep_dt * acc
                    if qd.static(self._solver.has_movable_boundary):
                        if acc.norm_sqr() > 0.0:
                            # Every boundary neighbor takes its share of the reaction.
                            acc_share = acc / self.boundary_fraction[i_p, i_b]
                            self._solver.sh_boundary.for_all_neighbors_of_pos_in_cells(
                                i_p,
                                self._solver.particles_reordered[i_p, i_b].pos,
                                -1,
                                self._solver.boundary_particles_reordered.pos,
                                self._support_radius,
                                acc_share,
                                self._task_apply_pinning_reaction,
                                i_b,
                                n_cells=self._n_cells,
                            )

    def prepare(self):
        self._kernel_compute_interfaces()

    def solve(self):
        self._kernel_compute_acc()

    def correct(self):
        if self._has_pinning:
            self._kernel_apply_pinning()

    @property
    def support_radius(self):
        """
        Radius of the neighborhood that estimates the interface areas.
        """
        return self._support_radius
