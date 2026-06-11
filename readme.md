\# AKB Mirror Design Optimization



This repository provides the code accompanying our work on the analytical–evolutionary design optimization of Advanced Kirkpatrick–Baez (AKB) X-ray focusing mirrors.



The goal of the project is to provide a practical design framework for Wolter-type AKB systems under realistic beamline and engineering constraints, including mirror spacing, working distance, total package length, grazing-angle limits, mirror length limits, aperture requirements, and allowable surface-slope range.



Unlike a direct full-space search over all optical variables, the proposed framework uses analytical relations to organize and reduce the AKB design space, and then applies multi-objective evolutionary optimization to explore feasible designs. The output is not a single design, but a set of candidate AKB layouts and Pareto fronts that allow the user to inspect trade-offs between horizontal and vertical focal sizes, working distance, manufacturability, and layout constraints.



\## Features



\- Design optimization for Wolter-type AKB mirror systems.

\- Support for beamline-specific constraints, including:

&#x20; - source-to-focus distance,

&#x20; - working-distance bounds,

&#x20; - mirror-gap requirements,

&#x20; - mirror-length limits,

&#x20; - total AKB package length,

&#x20; - grazing-incidence angle limits,

&#x20; - surface-slope range limits.

\- Analytical feasibility bounds for reducing the search space.

\- Multi-objective optimization using an evolutionary strategy.

\- Pareto-front output for comparing candidate designs.

\- Utilities for evaluating focal-size estimates, mirror parameters, and constraint compliance.



\## Background



Advanced Kirkpatrick–Baez mirrors can be regarded as one-dimensional Wolter-type optical systems arranged in two orthogonal directions. Compared with conventional KB mirrors, AKB optics can provide improved tolerance to incident-angle fluctuations and reduced aberration under appropriate geometry. However, their design is more strongly constrained by the coupled relationships among mirror positions, grazing angles, common-focus geometry, mirror length, working distance, and manufacturability.



This code implements a design workflow intended to make these coupled relationships explicit. The analytical part of the framework provides parameter bounds and feasibility relations; the numerical optimization part searches within this reduced space to identify feasible AKB layouts and Pareto-optimal focusing performance.



\## Example design cases



The repository includes example workflows for two representative AKB design cases:



1\. \*\*Total-reflection AKB design\*\*



&#x20;  A long-working-distance AKB design using total reflection, with a calculated focal size on the order of tens of nanometers under the specified beamline constraints.



2\. \*\*Multilayer-coated AKB design\*\*



&#x20;  A theoretical high-NA design case using multilayer reflection for the downstream elliptic mirrors. This example is intended to illustrate the accessible high-resolution design space of the framework. It is a numerical design study and does not imply experimental validation.



\## Quick start



Run the jupyter-notebook file



The output typically includes:



\* optimized AKB design variables,

\* mirror lengths and positions,

\* grazing angles,

\* working distance,

\* estimated horizontal and vertical focal sizes,

\* Pareto-front figures.



\## Main input parameters



The main design parameters include:



| Parameter                        | Meaning                                     |

| -------------------------------- | ------------------------------------------- |

| `d\_sf`                           | Source-to-focus distance                    |

| `WD\_min`, `WD\_max`               | Working-distance bounds                     |

| `L\_min`, `L\_max`                 | Mirror-length bounds                        |

| `L\_all\_max`                      | Maximum allowed AKB package length          |

| `D12`, `D23`, `D34`              | Minimum mirror gaps                         |

| `theta\_h\_min`, `theta\_h\_max`     | Grazing-angle bounds for hyperbolic mirrors |

| `theta\_e\_min`, `theta\_e\_max`     | Grazing-angle bounds for elliptic mirrors   |

| `slope\_range\_max`                | Allowable surface-slope range               |

| `photon\_energy` or `wavelength`  | X-ray photon energy or wavelength           |



Additional constraints or penalty terms can be added to account for specific beamline requirements, metrology limits, or tolerance budgets.



\## Output interpretation



The optimizer returns a population of feasible or near-feasible AKB designs. The Pareto front should be interpreted as a trade-off map rather than as a single best answer. In many practical cases, the final design should be selected by considering:



\* horizontal and vertical focal sizes,

\* working distance,

\* mirror package length,

\* surface-slope range,

\* grazing-incidence angle margin,

\* mirror-gap margin,

\* coating feasibility,

\* alignment and metrology tolerance.



The code reports both optical performance metrics and constraint margins to support this selection.



\## Validation and limitations



The analytical bounds used in the framework are derived under grazing-incidence, near-paraxial AKB assumptions. They are used to reduce the search space and guide the optimization, not to replace optical validation.



Final designs should be checked using exact conic geometry, ray tracing, and, when necessary, wave-optical propagation. 



This code uses the SciencePlots library (https://github.com/garrettj403/SciencePlots).



\## Citation



If you use this code, please cite the paper:
“Geometry-constrained bilevel optimization of advanced Kirkpatrick–Baez optics: closed-form feasibility and multi-objective design,” to appear in Optics Express.



\## License



This project is released under the `MIT License` license. See `LICENSE` for details.



\## Contact



For questions, bug reports, or suggestions, please open an issue on GitHub or contact:



```text

Jianan Xie

xiejn@mail.nankai.edu.cn

```



```

```



