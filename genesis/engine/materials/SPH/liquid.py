from genesis.typing import NonNegativeFloat, PositiveFloat

from .base import Base, SamplerType


class Liquid(Base):
    """
    The liquid material class for SPH.

    Parameters
    ----------
    rest_density : float, optional
        The rest density (kg/m³). Default is 1000.0.
    viscosity : float, optional
        The kinematic viscosity of the liquid (m^2/s). With the default SPH solver, a viscosity too high for the
        timestep is integrated implicitly, which stays stable but costs an iterative solve per substep. Default is
        0.005.
    boundary_viscosity : float, optional
        Viscosity between the liquid and the rigid geoms it touches, which only applies to the default SPH solver.
        Higher values make the liquid stick to the walls and drag along moving geoms (no-slip), but past the
        stability limit of the timestep they cost an iterative solve per substep. Zero lets the liquid slide freely
        along the walls. Default is 0.0.
    yield_stress : float, optional
        Yield stress of the liquid (Pa), which only applies to the default SPH solver. A liquid with a yield stress
        (ketchup, toothpaste, mud) holds its shape like a solid under stresses below it and flows above it. Together
        with `flow_index`, it makes the liquid follow the Herschel-Bulkley model: its kinematic viscosity at the shear
        rate g (1/s) is `yield_stress / (rest_density * g) + viscosity * g ** (flow_index - 1)`, capped at
        `viscosity_max`. Default is 0.0.
    flow_index : float, optional
        Flow index of the Herschel-Bulkley model, which only applies to the default SPH solver. Below 1 the liquid
        thins as it is sheared, above 1 it thickens, and at 1 `viscosity` is its plain kinematic viscosity. For other
        values, `viscosity` is the consistency of the liquid over its rest density (m^2/s^(2 - flow_index)). Default
        is 1.0.
    viscosity_max : float, optional
        Upper bound of the kinematic viscosity (m^2/s) of a liquid with a yield stress or a flow index other than 1,
        which it reaches as it comes to rest. The liquid creeps at this viscosity instead of standing perfectly
        still, so higher values hold a shape longer, but make the implicit viscosity solve slower to converge.
        Default is 1.0.
    surface_tension : float, optional
        The surface tension of the liquid. Default is 0.01.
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
    stiffness: PositiveFloat = 50000.0
    exponent: PositiveFloat = 7.0
    viscosity: NonNegativeFloat = 0.005
    boundary_viscosity: NonNegativeFloat = 0.0
    yield_stress: NonNegativeFloat = 0.0
    flow_index: PositiveFloat = 1.0
    viscosity_max: PositiveFloat = 1.0
    surface_tension: NonNegativeFloat = 0.01
    vorticity: NonNegativeFloat = 0.01
    angular_viscosity: NonNegativeFloat = 0.1
    microinertia: PositiveFloat = 2.0
    sampler: SamplerType = "regular"

    @property
    def is_non_newtonian(self) -> bool:
        """Whether the viscosity of the liquid depends on its shear rate."""
        return self.yield_stress > 0.0 or self.flow_index != 1.0

    @property
    def viscosity_bound(self) -> float:
        """Largest kinematic viscosity the liquid can reach."""
        return self.viscosity_max if self.is_non_newtonian else self.viscosity
