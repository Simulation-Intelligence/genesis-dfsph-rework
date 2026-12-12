import argparse
import math
import os

import genesis as gs

# Honey at 18 C on paper: surface tension against the air (N/m) and contact angle on the surface (degrees).
SURFACE_TENSION = 0.4
CONTACT_ANGLE = 70.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=4e-4,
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

    # The energy of the dry surface over the surface tension of the liquid is the cosine of the contact angle.
    scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            # coup_vapor_tension=SURFACE_TENSION * math.cos(math.radians(CONTACT_ANGLE)),
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.015),
            radius=0.005,
        ),
        material=gs.materials.SPH.Liquid(
            rest_density=1420.0,
            viscosity=0.001,
            boundary_viscosity=0.001,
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
