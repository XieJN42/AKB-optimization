# AKB Mirror Design Optimization



This repository provides the code accompanying our work on the analytical–evolutionary design optimization of Advanced Kirkpatrick–Baez (AKB) X-ray focusing mirrors.



The goal of the project is to provide a practical design framework for Wolter-type AKB systems under realistic beamline and engineering constraints, including mirror spacing, working distance, total package length, grazing-angle limits, mirror length limits, aperture requirements, and allowable surface-slope range.



Unlike a direct full-space search over all optical variables, the proposed framework uses analytical relations to organize and reduce the AKB design space, and then applies multi-objective evolutionary optimization to explore feasible designs. The output is not a single design, but a set of candidate AKB layouts and Pareto fronts that allow the user to inspect trade-offs between horizontal and vertical focal sizes, working distance, manufacturability, and layout constraints.



## Features



- Design optimization for Wolter-type AKB mirror systems.
- Support for beamline-specific constraints, including:
  - source-to-focus distance
  - working-distance bounds
  - mirror-gap requirements
  - mirror-length limits
  - total AKB package length
  - grazing-incidence angle limits
  - surface-slope range limits
- Analytical feasibility bounds for reducing the search space.
- Multi-objective optimization using an evolutionary strategy.
- Pareto-front output for comparing candidate designs.
- Utilities for evaluating focal-size estimates, mirror parameters, and constraint compliance.



## Background



Advanced Kirkpatrick–Baez mirrors can be regarded as one-dimensional Wolter-type optical systems arranged in two orthogonal directions. Compared with conventional KB mirrors, AKB optics can provide improved tolerance to incident-angle fluctuations and reduced aberration under appropriate geometry. However, their design is more strongly constrained by the coupled relationships among mirror positions, grazing angles, common-focus geometry, mirror length, working distance, and manufacturability.



This code implements a design workflow intended to make these coupled relationships explicit. The analytical part of the framework provides parameter bounds and feasibility relations; the numerical optimization part searches within this reduced space to identify feasible AKB layouts and Pareto-optimal focusing performance.



## Example design cases



The repository includes example workflows for two representative AKB design cases:

1. **Total-reflection AKB design**: A long-working-distance AKB design using total reflection, with a calculated focal size on the order of tens of nanometers under the specified beamline constraints.
2. **Multilayer-coated AKB design**: A theoretical high-NA design case using multilayer reflection for the downstream elliptic mirrors. This example is intended to illustrate the accessible high-resolution design space of the framework. It is a numerical design study and does not imply experimental validation.

## Quick Start

Run the provided Jupyter Notebook file.

The output typically includes:
- Optimized AKB design variables
- Mirror lengths and positions
- Grazing angles
- Working distance
- Estimated horizontal and vertical focal sizes
- Pareto-front figures

## Main Input Parameters

The main design parameters include:

| Parameter | Meaning |
| --- | --- |
| `d_sf` | Source-to-focus distance |
| `WD_min`, `WD_max` | Working-distance bounds |
| `L_min`, `L_max` | Mirror-length bounds |
| `L_all_max` | Maximum allowed AKB package length |
| `D12`, `D23`, `D34` | Minimum mirror gaps |
| `theta_h_min`, `theta_h_max` | Grazing-angle bounds for hyperbolic mirrors |
| `theta_e_min`, `theta_e_max` | Grazing-angle bounds for elliptic mirrors |
| `slope_range_max` | Allowable surface-slope range |
| `photon_energy` or `wavelength` | X-ray photon energy or wavelength |

Additional constraints or penalty terms can be added to account for specific beamline requirements, metrology limits, or tolerance budgets.

## Output Interpretation

The optimizer returns a population of feasible or near-feasible AKB designs. The Pareto front should be interpreted as a trade-off map rather than a single best answer. In many practical cases, the final design should be selected by considering:

- Horizontal and vertical focal sizes
- Working distance
- Mirror package length
- Surface-slope range
- Grazing-incidence angle margin
- Mirror-gap margin
- Coating feasibility
- Alignment and metrology tolerance

The code reports both optical performance metrics and constraint margins to support this selection.

## Validation and Limitations

The analytical bounds used in the framework are derived under grazing-incidence, near-paraxial AKB assumptions. They are used to reduce the search space and guide the optimization, not to replace optical validation.

Final designs should be checked using exact conic geometry, ray tracing, and, when necessary, wave-optical propagation. 

> **⚠️ Note on Plotting:** This code uses the [SciencePlots](https://github.com/garrettj403/SciencePlots) library to format figures for scientific publications. Please ensure you have it installed (`pip install SciencePlots`) and note that it **requires a working LaTeX installation** on your system to render the fonts correctly.

## Citation

If you use this code, please cite our paper:

> "Geometry-constrained bilevel optimization of advanced Kirkpatrick–Baez optics: closed-form feasibility and multi-objective design," *to appear in Optics Express*.

## License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.

## Contact

For questions, bug reports, or suggestions, please open an [Issue](../../issues) on GitHub or contact:

**Jianan Xie**  
📧 [xiejn@mail.nankai.edu.cn](mailto:xiejn@mail.nankai.edu.cn)



