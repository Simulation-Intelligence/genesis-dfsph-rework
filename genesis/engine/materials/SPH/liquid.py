from genesis.typing import NonNegativeFloat, PositiveFloat

from .base import Base, SamplerType


class Liquid(Base):
    """
    The liquid material class for SPH.

    Parameters
    ----------
    rest_density : float, optional
        The rest density (kg/m^3). Default is 1000.0.
    viscosity : float, optional
        The kinematic viscosity of the liquid (m^2/s). A viscosity too high for the timestep is integrated implicitly,
        which stays stable but costs an iterative solve per substep. Default is 0.005.
    boundary_viscosity : float, optional
        Viscosity between the liquid and the rigid geoms it touches. Higher values make the liquid stick to the walls
        and drag along moving geoms (no-slip), but past the stability limit of the timestep they cost an iterative solve
        per substep. Zero lets the liquid slide freely along the walls. Default is 0.0.
    surface_tension : float, optional
        Surface tension of the liquid against the air (N/m), e.g. 0.072 for water. It rounds drops and thin streams,
        and holds a puddle at a finite thickness. It costs a wider neighbor search per substep, and it is integrated
        explicitly, so the timestep has to stay below a limit that shrinks with the particle size, above which the
        scene refuses to build. Default is 0.0.
    cohesion : float, optional
        Strength of an attraction between neighboring particles. It keeps splashes and thin streams from scattering into
        isolated particles at almost no cost, where `surface_tension` costs a wider neighbor search and bounds the
        timestep. It has no physical unit and its effect depends on the particle size, so it has to be tuned by eye, and
        it rounds drops and wets geoms in no measurable way. High values pack the particles tighter than the rest
        density. Zero disables it. Default is 0.0.
    boundary_tension : float, optional
        Energy per unit area of the interface between the liquid and any rigid geom (N/m), which only applies to a
        liquid with a surface tension. It adds to `coup_liquid_tension` of the rigid material: higher values make the
        liquid bead up on every geom, zero leaves wetting to the rigid materials alone. Default is 0.0.
    vorticity : float, optional
        Coupling strength between the flow and the micro-rotation of the particles, which only applies when the scene
        models micro-rotation (`scene.add_sph_force(gs.sph.Micropolar())`). Higher values inject more small-scale
        swirl, but too high values make the flow noisy. Default is 0.01.
    angular_viscosity : float, optional
        Viscosity of the micro-rotation field, which only applies when the scene models micro-rotation. Higher
        values smooth the micro-rotation between neighbors and keep the swirls coherent, but damp them faster.
        Default is 0.1.
    microinertia : float, optional
        Micro-inertia of the particles, which only applies when the scene models micro-rotation. Lower values let
        the micro-rotation follow the flow faster, but require a smaller time step to stay stable. Default is 2.0.
    sampler : str, optional
        Particle sampler. Defaults to 'regular' for numerical stability with SPH.
    """

    rest_density: PositiveFloat = 1000.0
    viscosity: NonNegativeFloat = 0.005
    boundary_viscosity: NonNegativeFloat = 0.0
    surface_tension: NonNegativeFloat = 0.0
    cohesion: NonNegativeFloat = 0.0
    boundary_tension: NonNegativeFloat = 0.0
    vorticity: NonNegativeFloat = 0.01
    angular_viscosity: NonNegativeFloat = 0.1
    microinertia: PositiveFloat = 2.0
    sampler: SamplerType = "regular"
