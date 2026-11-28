# Third-Party Notices

This file documents third-party software and reference material relevant to Apogee-Workbench.
It is provided for attribution/compliance convenience; license texts and upstream
repositories remain authoritative.

## NASA GMAT (reference/adaptation attribution)

- **Project**: General Mission Analysis Tool (GMAT)
- **Upstream**: https://sourceforge.net/projects/gmat/ and NASA/GMAT source distributions
- **License**: Apache License 2.0
- **Copyright**: United States Government as represented by the Administrator of the
  National Aeronautics and Space Administration (per GMAT license/headers)
- **Local license text**: `LICENSES/GMAT-APACHE-2.0.txt`
- **Reference snapshot inspected**: `/home/nate/projects/.gmat-reference`, commit
  `b8aec552a8f34a9212063adc3f249bd2315397a3` (read-only; not built/executed)
- **Installed GMAT inspected read-only**: `C:\Users\comp\Software\gmat-win-R2025a\GMAT_R2025a`

### GMAT-derived/adapted material in this repository

| Apogee-Workbench file | GMAT reference | Nature of use | Notes |
|---|---|---|---|
| `libs/astro_core/src/integrator.cpp` | `src/base/propagator/PrinceDormand78.cpp` | Numerical tableau/reference adaptation | Prince–Dormand 7(8) coefficients adapted; GMAT source attributes table to Prince & Dormand (1981) and notes GSFC supplied coefficients. Independent SI/Eigen stepping implementation. |
| `libs/astro_core/src/dynamics.cpp` | `src/base/forcemodel/DragForce.cpp`, `SolarRadiationPressure.cpp`, `HarmonicField.cpp` | Algorithmic reference | No GMAT implementation code copied; independent SI formulations. |
| `libs/astro_core/src/frames.cpp` | `src/base/coordsystem/*` | Convention/reference | Independent IAU-76/FK5 engineering approximation; lower-fidelity than full IERS/GMAT frame stack. |
| `libs/astro_core/src/ephemeris.cpp` | GMAT ephemeris model conventions (reference) | Convention/reference | Independent JPL approximate Kepler implementation; not VSOP87/DE/GMAT ephemeris files. |
| `libs/astro_core/src/mission.cpp` | GMAT mission/solver workflow conventions (reference) | Workflow/reference | Independent implementation. |

GMAT NOTICE requirement: GMAT's Apache-2.0 distribution does not include a separate NOTICE file in the inspected reference snapshot; Apache-2.0 section 4(d) therefore requires preserving applicable copyright/patent/trademark/attribution notices from source files, not inventing a GMAT NOTICE. Apogee-Workbench preserves attribution in `NOTICE`, this file, and source headers.

## Build/runtime dependencies

These dependencies are resolved via local/system packages or pinned CMake FetchContent.
They are not vendored into the Apogee-Workbench source tree by this repository.

| Dependency | Version/Pin | SPDX | License | Attribution / obligations |
|---|---:|---|---|---|
| Eigen3 | 3.4.0 | MPL-2.0 | Mozilla Public License 2.0 | Include MPL license when distributing Eigen source; preserve notices. Modified MPL-covered files must remain available under MPL. Apogee-Workbench does not modify Eigen source. |
| Dear ImGui | docking `144727fad6ded3055d388dadc4072c9c25ee1891` | MIT | MIT | Include copyright and permission notice in copies/substantial portions. |
| ImPlot | v1.1 | MIT | MIT | Include copyright and permission notice in copies/substantial portions. |
| GLFW | 3.4 | Zlib | zlib/libpng | Keep license notice; altered source versions must be marked; do not misrepresent origin. |
| GLAD | v2.0.8 (generated loader) | MIT AND Apache-2.0 AND MIT-Khronos-like | See GLAD LICENSE | GLAD generator/source is MIT; generated code includes Khronos XML/spec-derived material under Apache-2.0/MIT-style Khronos terms depending on files. Preserve notices in generated files when distributed. |
| nlohmann/json | v3.12.0 | MIT | MIT | Include copyright and permission notice in copies/substantial portions. |
| Catch2 | v3.16.1 | BSL-1.0 | Boost Software License 1.0 | Include BSL copyright/license notice in source copies; not required for compiled object/executable output alone. |

## NASA trademark / non-affiliation / export guidance (best-practice summary)

- **No affiliation/endorsement**: Clearly state Apogee-Workbench is independent and not affiliated with, endorsed by, or sponsored by NASA. Do not use NASA logos/insignia/meatball/worm in project branding.
- **Nominative use**: Referencing NASA GMAT/Copernicus by name for factual/descriptive comparison is acceptable when accurate and not confusing.
- **No restricted materials**: Do not include NASA Copernicus source, binaries, IDECK files, restricted data, or non-public/export-controlled materials. This repository audit found no such files in the source tree.
- **Export/ITAR/EAR**: This is general engineering software; maintainers should avoid adding controlled technical data, munitions-related implementation data, or restricted NASA artifacts. If controlled material is ever suspected, remove it and obtain qualified legal/export review before publication.

Sources reviewed (retrieved 2026-11-28): NASA Media Usage Guidelines https://www.nasa.gov/nasa-brand-center/images-and-media/ ; NASA Brand Guidelines https://www.nasa.gov/nasa-brand-center/brand-guidelines/ ; GMAT License.txt in inspected reference snapshot; Apache License 2.0 https://www.apache.org/licenses/LICENSE-2.0 ; Eigen COPYING.README/MPL https://www.mozilla.org/MPL/2.0/ ; Dear ImGui LICENSE https://raw.githubusercontent.com/ocornut/imgui/master/LICENSE.txt ; ImPlot LICENSE https://raw.githubusercontent.com/epezent/implot/master/LICENSE ; GLFW LICENSE https://raw.githubusercontent.com/glfw/glfw/master/LICENSE.md ; GLAD LICENSE https://raw.githubusercontent.com/Dav1dde/glad/glad2/LICENSE ; nlohmann/json LICENSE https://raw.githubusercontent.com/nlohmann/json/develop/LICENSE.MIT ; Catch2 LICENSE https://raw.githubusercontent.com/catchorg/Catch2/devel/LICENSE.txt .
