import argparse
import math
import os

import genesis as gs

# Honey parameters (surface tension, density, viscosity) were made to match the r2s experiment.
SURFACE_TENSION = 0.07
# This depends on what material it's in contact with. This is about what it looked like for paper in my tests.
CONTACT_ANGLE = 120.0

boundary_tension = SURFACE_TENSION * math.cos(math.radians(CONTACT_ANGLE))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-4,
            # Using substeps=1 results in boundary creep as the viscosity goes before the pressure solve.
            # Putting viscosity after pressure solve can result in explosions though, so it's probably best to just substep it.
            substeps=10,
        ),
        sph_options=gs.options.SPHOptions(
            lower_bound=(-0.02, -0.02, -0.002),
            upper_bound=(0.02, 0.02, 0.04),
            particle_size=6e-4,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.06, -0.06, 0.04),
            camera_lookat=(0.0, 0.0, 0.005),
            camera_fov=40,
        ),
        show_viewer=args.vis,
    )

    scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            coup_vapor_tension=max(boundary_tension, 0.0),
            coup_liquid_tension=max(-boundary_tension, 0.0),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.015),
            radius=0.005,
        ),
        material=gs.materials.SPH.Liquid(
            rest_density=1420.0,
            viscosity=0.014,
            boundary_viscosity=0.014,
            surface_tension=SURFACE_TENSION,
        ),
        surface=gs.surfaces.Default(
            color=(0.85, 0.5, 0.1, 1.0),
        ),
    )

    scene.build()

    horizon = 5000 if "PYTEST_VERSION" not in os.environ else 5
    for i in range(horizon):
        scene.step()


if __name__ == "__main__":
    main()
