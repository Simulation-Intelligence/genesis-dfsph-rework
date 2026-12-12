import numpy as np

import pytest

import genesis as gs
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from ..utils.assertions import assert_allclose


@pytest.mark.required
def test_surface_tension_sets_drop_oscillation_period(show_viewer):
    GAMMA = 0.072
    RHO = 1000.0
    DT = 4e-4
    STRETCH = 0.2

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=5e-4,
            lower_bound=(-0.02, -0.02, 0.0),
            upper_bound=(0.02, 0.02, 0.04),
            max_neighbors=160,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.06, 0.0, 0.02),
            camera_lookat=(0.0, 0.0, 0.02),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    liquid = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.02),
            radius=5e-3,
        ),
        material=gs.materials.SPH.Liquid(
            rest_density=RHO,
            viscosity=0.0,
            surface_tension=GAMMA,
        ),
    )
    scene.build()

    # The sampled drop first packs into its rest state, which the surface tension is calibrated on.
    for _ in range(100):
        scene.step()

    # Stretching flow of the fundamental mode of a free drop, whose angular frequency only depends on the surface
    # tension (Rayleigh): omega^2 = 8 * gamma / (rho * R^3).
    sph_solver = scene.sph_solver
    radius = (3.0 * sph_solver.n_particles * sph_solver.particle_volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    omega = np.sqrt(8.0 * GAMMA / (RHO * radius**3))
    pos = tensor_to_array(liquid.get_particles_pos())
    liquid.set_particles_vel(0.5 * STRETCH * omega * (pos - pos.mean(axis=0)) * (1.0, 1.0, -2.0))

    # The drop is the most oblate after a quarter period and the most prolate after three quarters.
    n_steps = int(0.9 * 2.0 * np.pi / (omega * DT))
    aspects = np.empty(n_steps)
    for i in range(n_steps):
        scene.step()
        pos = tensor_to_array(liquid.get_particles_pos())
        var = (pos - pos.mean(axis=0)).var(axis=0)
        aspects[i] = np.sqrt(2.0 * var[2] / (var[0] + var[1]))
    i_oblate = aspects.argmin()
    i_prolate = i_oblate + aspects[i_oblate:].argmax()
    assert aspects[i_oblate] < 1.0 - 0.5 * STRETCH
    assert aspects[i_prolate] > 1.0 + 0.5 * STRETCH
    assert_allclose((i_prolate - i_oblate) * DT, np.pi / omega, rtol=0.25)


@pytest.mark.required
def test_cohesion_holds_expanding_drop_together(show_viewer):
    DT = 2e-3
    RADIUS = 0.08
    RATE = 2.0
    N_STEPS = 50

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=0.01,
            lower_bound=(-0.8, -0.4, -0.4),
            upper_bound=(0.8, 0.4, 0.4),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -2.0, 0.0),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    liquids = []
    for pos_x, cohesion in ((-0.4, 0.0), (0.4, 0.01)):
        liquid = scene.add_entity(
            morph=gs.morphs.Sphere(
                pos=(pos_x, 0.0, 0.0),
                radius=RADIUS,
            ),
            material=gs.materials.SPH.Liquid(
                viscosity=0.0,
                cohesion=cohesion,
            ),
        )
        liquids.append(liquid)
    scene.build()

    dists_init = []
    for liquid in liquids:
        pos = tensor_to_array(liquid.get_particles_pos())
        offsets = pos - pos.mean(axis=0)
        liquid.set_particles_vel(RATE * offsets)
        dists_init.append(np.linalg.norm(offsets, axis=-1))
    for _ in range(N_STEPS):
        scene.step()
    dists = []
    for liquid in liquids:
        pos = tensor_to_array(liquid.get_particles_pos())
        dists.append(np.linalg.norm(pos - pos.mean(axis=0), axis=-1))

    # Nothing holds the particles of the first drop, which keep the velocity of the expansion.
    assert_allclose(dists[0].max(), dists_init[0].max() * (1.0 + RATE * N_STEPS * DT), rtol=0.05)
    assert dists[1].max() < dists_init[1].max() + scene.sph_solver.particle_size


@pytest.mark.required
def test_boundary_friction_follows_coulomb_law(show_viewer):
    GRAVITY = 9.81
    DT = 2e-4
    VEL = 0.3
    FRICTIONS = (0.0, 0.2, 0.5)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=1e-3,
            # The liquid is sampled at its rest density, so that it presses on the plane without settling first.
            particle_volume_factor=1.0,
            lower_bound=(-0.03, -0.08, -0.004),
            upper_bound=(0.06, 0.08, 0.02),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.015, -0.25, 0.12),
            camera_lookat=(0.015, 0.0, 0.0),
            camera_fov=30,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    liquids = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.0, pos_y, 0.0022),
                size=(0.03, 0.03, 0.004),
            ),
            material=gs.materials.SPH.Liquid(
                viscosity=1e-4,
                boundary_friction=friction,
            ),
        )
        for pos_y, friction in zip((-0.05, 0.0, 0.05), FRICTIONS)
    ]
    scene.build()

    # Thin slabs sliding on the plane: they spread too slowly for their weight to leave the plane.
    for liquid in liquids:
        liquid.set_velocity((VEL, 0.0, 0.0))
    for _ in range(25):
        scene.step()
    vels_start = [tensor_to_array(liquid.get_particles_vel())[:, 0].mean() for liquid in liquids]
    n_steps = 50
    for _ in range(n_steps):
        scene.step()

    # A sliding liquid slows down as a sliding block: friction is its coefficient times the weight.
    for liquid, friction, vel_start in zip(liquids, FRICTIONS, vels_start):
        vel = tensor_to_array(liquid.get_particles_vel())[:, 0].mean()
        assert_allclose((vel - vel_start) / (n_steps * DT), -friction * GRAVITY, atol=0.05, rtol=0.1)
