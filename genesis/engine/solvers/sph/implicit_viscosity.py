import time

import quadrants as qd

import genesis as gs

from .stats import SPHSolveStats
from .viscosity import Viscosity


class ImplicitViscosity(Viscosity):
    """
    Viscosity integrated implicitly, by solving a linear system for the velocities at the end of the substep.

    It follows Weiler et al. 2018, "A Physically Consistent Implicit Viscosity Solver for SPH Fluids". Its strength is
    set per material by `viscosity` between fluid particles and by `boundary_viscosity` against the rigid geoms. It
    stays stable at any viscosity and timestep, which suits highly viscous fluids such as honey or mud, but every
    substep pays for an iterative solve that visits the neighbors once per iteration.

    Parameters
    ----------
    max_iterations : int, optional
        Maximum number of iterations of the solve per substep. Defaults to 100.
    max_error : float, optional
        Residual of the linear system, relative to its right-hand side, below which the solve stops. Lower values
        follow the viscosity more faithfully but take more iterations. Defaults to 0.01.
    """

    def __init__(self, max_iterations=100, max_error=0.01):
        super().__init__()
        if max_iterations < 1:
            gs.raise_exception("`max_iterations` must be at least 1.")
        if max_error <= 0.0:
            gs.raise_exception("`max_error` must be positive.")
        self._max_iterations = max_iterations
        self._max_error = max_error
        self._stats = SPHSolveStats()

    def build(self, solver):
        super().build(solver)

        # The system reads A v = b, one 3x3 block per pair of neighbors, with A = I - dt * L and L the linear map from
        # the velocities to the viscous accelerations. It is solved by preconditioned conjugate gradient (CG), with
        # every row scaled by the mass of its particle, which makes the system symmetric (see func_fluid_pair_weight).
        shape = (solver.n_particles, solver._B)
        # Solution, residual, search direction and its image by the scaled system.
        self.cg_x = qd.field(gs.qd_vec3, shape=shape)
        self.cg_r = qd.field(gs.qd_vec3, shape=shape)
        self.cg_p = qd.field(gs.qd_vec3, shape=shape)
        self.cg_Ap = qd.field(gs.qd_vec3, shape=shape)
        # Right-hand side, which holds the velocities at the start of the substep and those of the boundary.
        self.rhs = qd.field(gs.qd_vec3, shape=shape)
        # Diagonal block of A for each particle, and its inverse, which is the block Jacobi preconditioner.
        self.diag = qd.field(gs.qd_mat3, shape=shape)
        self.diag_inv = qd.field(gs.qd_mat3, shape=shape)
        # Per-environment reductions of the CG iterations.
        self.envs_rz = qd.field(gs.qd_float, shape=(solver._B,))
        self.envs_rz_next = qd.field(gs.qd_float, shape=(solver._B,))
        self.envs_pAp = qd.field(gs.qd_float, shape=(solver._B,))
        self.envs_r_norm2 = qd.field(gs.qd_float, shape=(solver._B,))
        self.envs_rhs_norm2 = qd.field(gs.qd_float, shape=(solver._B,))

    @property
    def particle_fields(self):
        # Velocity change of the previous solve, which the next solve starts from.
        return dict(viscosity_vel_diff=gs.qd_vec3)

    @qd.func
    def _task_compute_diag(self, i, j, ret: qd.template(), i_b):
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        ret.L_ii += self.func_fluid_pair_weight(i, j, i_b).outer_product(x_ij)

    @qd.func
    def _task_compute_boundary_diag(self, i, j, ret: qd.template(), i_b):
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        weight = self.func_boundary_pair_weight(i, j, i_b)
        ret.L_ii += weight.outer_product(x_ib)
        # The boundary velocity is known, so its part of the viscous acceleration goes to the right-hand side.
        ret.acc_rhs += self._solver.boundary_particles_reordered[j, i_b].vel.dot(x_ib) * weight

    @qd.func
    def _task_compute_off_diag_p(self, i, j, ret: qd.template(), i_b):
        x_ij = self._solver.particles_reordered[i, i_b].pos - self._solver.particles_reordered[j, i_b].pos
        ret += self.cg_p[j, i_b].dot(x_ij) * self.func_fluid_pair_weight(i, j, i_b)

    @qd.func
    def _func_compute_Ap(self, i, i_b):
        """
        Store the image of the search direction by the scaled system for the fluid particle i.
        """
        off_diag = qd.Vector.zero(gs.qd_float, 3)
        self._solver.sh.for_all_neighbors(
            i,
            self._solver.particles_reordered.pos,
            self._solver.support_radius,
            off_diag,
            self._task_compute_off_diag_p,
            i_b,
        )
        i_m = self._solver.particles_reordered[i, i_b].material
        self.cg_Ap[i, i_b] = self._solver.materials[i_m].mass * (
            self.diag[i, i_b] @ self.cg_p[i, i_b] + self._solver.substep_dt * off_diag
        )

    @qd.func
    def _func_max_rel_residual(self):
        max_rel_residual = gs.qd_float(0.0)
        for i_b in range(self.envs_rz.shape[0]):
            if self.envs_rhs_norm2[i_b] > 0.0:
                qd.atomic_max(max_rel_residual, qd.sqrt(self.envs_r_norm2[i_b] / self.envs_rhs_norm2[i_b]))
        return max_rel_residual

    @qd.kernel
    def _kernel_init_solve(self) -> float:
        """
        Assemble the system and the initial state of the CG iterations, and return the initial relative residual.
        """
        for i_b in range(self.envs_rz.shape[0]):
            self.envs_rz[i_b] = 0.0
            self.envs_r_norm2[i_b] = 0.0
            self.envs_rhs_norm2[i_b] = 0.0

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                ret = qd.Struct(L_ii=qd.Matrix.zero(gs.qd_float, 3, 3), acc_rhs=qd.Vector.zero(gs.qd_float, 3))
                self._solver.sh.for_all_neighbors(
                    i_p,
                    self._solver.particles_reordered.pos,
                    self._solver.support_radius,
                    ret,
                    self._task_compute_diag,
                    i_b,
                )
                if qd.static(self._has_boundary_viscosity):
                    self._solver.sh_boundary.for_all_neighbors_of_pos(
                        i_p,
                        self._solver.particles_reordered[i_p, i_b].pos,
                        -1,
                        self._solver.boundary_particles_reordered.pos,
                        self._solver.support_radius,
                        ret,
                        self._task_compute_boundary_diag,
                        i_b,
                    )

                diag = qd.Matrix.identity(gs.qd_float, 3) - self._solver.substep_dt * ret.L_ii
                self.diag[i_p, i_b] = diag
                self.diag_inv[i_p, i_b] = diag.inverse()
                vel = self._solver.particles_reordered[i_p, i_b].vel
                self.rhs[i_p, i_b] = vel - self._solver.substep_dt * ret.acc_rhs
                # The solve starts from the velocity change of the previous substep. It goes through the search
                # direction first, so that the image of the initial guess comes from the same function as the others.
                self.cg_x[i_p, i_b] = vel + self._solver.particles_reordered[i_p, i_b].viscosity_vel_diff
                self.cg_p[i_p, i_b] = self.cg_x[i_p, i_b]

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                self._func_compute_Ap(i_p, i_b)

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                i_m = self._solver.particles_reordered[i_p, i_b].material
                mass = self._solver.materials[i_m].mass
                rhs = mass * self.rhs[i_p, i_b]
                r = rhs - self.cg_Ap[i_p, i_b]
                z = self.diag_inv[i_p, i_b] @ r / mass
                self.cg_r[i_p, i_b] = r
                self.cg_p[i_p, i_b] = z
                self.envs_rz[i_b] += r.dot(z)
                self.envs_r_norm2[i_b] += r.norm_sqr()
                self.envs_rhs_norm2[i_b] += rhs.norm_sqr()

        return self._func_max_rel_residual()

    @qd.kernel
    def _kernel_solve_iteration(self) -> float:
        """
        Run one CG iteration in every environment and return the worst relative residual over the environments.
        """
        for i_b in range(self.envs_rz.shape[0]):
            self.envs_pAp[i_b] = 0.0
            self.envs_rz_next[i_b] = 0.0
            self.envs_r_norm2[i_b] = 0.0

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                self._func_compute_Ap(i_p, i_b)
                self.envs_pAp[i_b] += self.cg_p[i_p, i_b].dot(self.cg_Ap[i_p, i_b])

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                # An environment whose residual vanished has a null search direction, which must leave it untouched.
                alpha = gs.qd_float(0.0)
                if self.envs_pAp[i_b] > 0.0:
                    alpha = self.envs_rz[i_b] / self.envs_pAp[i_b]
                self.cg_x[i_p, i_b] += alpha * self.cg_p[i_p, i_b]
                r = self.cg_r[i_p, i_b] - alpha * self.cg_Ap[i_p, i_b]
                i_m = self._solver.particles_reordered[i_p, i_b].material
                z = self.diag_inv[i_p, i_b] @ r / self._solver.materials[i_m].mass
                self.cg_r[i_p, i_b] = r
                # The image of the search direction is consumed, so it holds the preconditioned residual from here on.
                self.cg_Ap[i_p, i_b] = z
                self.envs_rz_next[i_b] += r.dot(z)
                self.envs_r_norm2[i_b] += r.norm_sqr()

        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                beta = gs.qd_float(0.0)
                if self.envs_rz[i_b] > 0.0:
                    beta = self.envs_rz_next[i_b] / self.envs_rz[i_b]
                self.cg_p[i_p, i_b] = self.cg_Ap[i_p, i_b] + beta * self.cg_p[i_p, i_b]

        for i_b in range(self.envs_rz.shape[0]):
            self.envs_rz[i_b] = self.envs_rz_next[i_b]

        return self._func_max_rel_residual()

    @qd.func
    def _task_apply_boundary_force(self, i, j, ret: qd.template(), i_b):
        x_ib = self._solver.particles_reordered[i, i_b].pos - self._solver.boundary_particles_reordered[j, i_b].pos
        v_ib = ret - self._solver.boundary_particles_reordered[j, i_b].vel
        acc = v_ib.dot(x_ib) * self.func_boundary_pair_weight(i, j, i_b)
        self._solver._func_add_boundary_force(i, j, i_b, acc)

    @qd.kernel
    def _kernel_apply_solve(self):
        """
        Add the acceleration that brings every velocity to its solved value, and return its reaction to the links.
        """
        for i_p, i_b in qd.ndrange(self.cg_x.shape[0], self.cg_x.shape[1]):
            if self._solver.particles_reordered[i_p, i_b].active:
                vel_diff = self.cg_x[i_p, i_b] - self._solver.particles_reordered[i_p, i_b].vel
                self._solver.particles_reordered[i_p, i_b].viscosity_vel_diff = vel_diff
                self._solver.particles_reordered[i_p, i_b].acc += vel_diff / self._solver.substep_dt

                if qd.static(self._has_boundary_viscosity and self._solver.has_movable_boundary):
                    # The links react to the viscous acceleration at the solved velocity.
                    vel = self.cg_x[i_p, i_b]
                    self._solver.sh_boundary.for_all_neighbors_of_pos(
                        i_p,
                        self._solver.particles_reordered[i_p, i_b].pos,
                        -1,
                        self._solver.boundary_particles_reordered.pos,
                        self._solver.support_radius,
                        vel,
                        self._task_apply_boundary_force,
                        i_b,
                    )

    def solve(self):
        if self.is_recording_stats:
            # The kernels queued so far would otherwise be timed as part of this solve.
            qd.sync()
            time_start = time.perf_counter()

        n_iters = 0
        error = self._kernel_init_solve()
        while error > self._max_error and n_iters < self._max_iterations:
            error = self._kernel_solve_iteration()
            n_iters += 1
        gs.logger.debug(f"SPH implicit viscosity solve: {n_iters} iterations, relative residual {error:.4g}")

        self._kernel_apply_solve()

        if self.is_recording_stats:
            qd.sync()
            self._stats.n_iters += n_iters
            self._stats.error = error
            self._stats.time += time.perf_counter() - time_start

    @property
    def stats(self):
        """
        Statistics of the solve over the last simulation step, whose error is the relative residual it stopped at.
        """
        return self._stats

    def clear_stats(self):
        self._stats.clear()

    @property
    def max_iterations(self):
        return self._max_iterations

    @property
    def max_error(self):
        return self._max_error
