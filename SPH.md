# Genesis SPH Solver Rework Notes

- Basic solver is DFSPH modeled after [SPlisHSPlasH's implementation](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/master/SPlisHSPlasH/DFSPH/TimeStepDFSPH.cpp); warm starting uses 1.0 coefficients (in contrast to SPlisHSPlasH's 0.5) which allows small substeps to be fairly efficient.
- Implicit viscosity is implemented with conjugate gradient, again copied from [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/master/SPlisHSPlasH/Viscosity/Viscosity_Weiler2018.cpp), and is warm started.
- Surface tension uses an explicit version of ["Unified Pressure, Surface Tension and Friction for SPH Fluids"](https://cg.informatik.uni-freiburg.de/publications/2024_TOG_unifiedPressureSurfaceTensionFriction_v1.pdf), with the friction removed.
    - This gives 3 different parameters that all only control the contact angle (in Fig 2. of that paper, there's $\gamma^{BV}$, $\gamma^{FB}$, $\gamma^{BF}$), with the actual angle being $\cos(\theta) = (\gamma^{BV} - \gamma^{BF} - \gamma^{FB}) / \gamma^{FV}$, which in-order are `coup_vapor_tension`, `coup_liquid_tension`, `boundary_tension`, and `surface_tension`. It seems to be better to use either positive `coup_vapor_tension` or positive `coup_liquid_tension` depending on whether the contact angle is >90, and make the other parameters 0, but I don't really get the specifics.
    - For an example of this running, see `examples/coupling/sph_surface_tension.py`.
    - This is currently missing the Fluid-Fluid coupling parameters, which would be necessary for two-phase effects.
- Currently, the boundary is handled via ["Consistent SPH Rigid-Fluid Coupling"](https://animation.rwth-aachen.de/media/papers/84/2023-VMV-SPH_ConsistentBoundaryHandling.pdf) (the Akinci 2013 option in SPlisHSPlasH). The boundary sampling currently uses furthest point sampling for objects, which is quadratic; it's cached so it usually isn't much of a problem, but still could be worth swapping out.
- For tuning, see the genesis-dfsph-r2s repository, which has some preliminary experiments comparing to reality.
    - For water, parameters are `rest_density = 1000.0`, `viscosity = 1e-6`, `surface_tension = 0.072`. In the pouring scene, the surface tension can be skipped and still get accurate results.
    - `sph_surface_tension.py` has somewhat-accurate values for honey: `rest_density = 1420.0`, `viscosity = 0.014`, `surface_tension = 0.07`
        - Probably worth checking a pouring scene for honey as well.
- Note: Adding particles during the simulation may result in the solver taking many iterations due to poor starting positions; this can be solved by ignoring new particles when deciding when to stop iterations, but I haven't done that yet.
- Without workgraph support, stopping the solver early requires CPU readback which causes pipeline stalls; for efficiency you can hardcode the number of iterations instead.


For any other questions, contact me at `entropylost@proton.me`.