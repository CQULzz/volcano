# Volcano V-Graph Exploration

This repository now keeps only the latest two-frustum planning workflow:

- smooth two-frustum terrain generation
- heading-dependent `(x, y, theta)` traversability
- V-graph exploration with local sensing
- Dubins / hybrid motion-primitive edge validation
- optional VTK visualization for the two-frustum scene

Older single-frustum, cylindrical-coordinate, figure-report, and intermediate
output experiments were removed so the project focuses on the final method.

## Files

```text
.
├── generate_two_frustum_traversability.py   # two-frustum terrain and x-y-theta traversability tools
├── explore_xytheta_planning.py              # latest V-graph exploration planner
├── view_two_frustum_traversability_vtk.py   # optional VTK viewer for the two-frustum scene
├── volcano_project_teacher_report.docx      # teacher-facing report
├── README.md
└── .gitignore
```

Generated images, GIFs, videos, bytecode, and cache folders are ignored by git.

## Method Summary

The terrain is represented as a height field:

```text
z = f(x, y)
```

For each state `(x, y, theta)`, traversability is evaluated with the
directional height derivative along the vehicle heading:

```text
D(theta) = dz/dx * cos(theta) + dz/dy * sin(theta)
traversable = abs(D(theta)) <= threshold
```

The exploration planner does not use the full map directly. The full
traversability volume is used as a simulation oracle, while the planner only
uses the currently observed `known_xy` cells. After each short execution
segment, the robot reveals nearby cells with a circular sensor radius and
replans.

The default exploration planner is V-graph based:

1. Add the current robot pose as the `odom` node.
2. Add reachable goal-region nodes if the goal area has been observed.
3. Add frontier nodes on the boundary between known and unknown space.
4. Add terrain-contour nodes around heading-restricted traversability regions.
5. Connect nearby nodes only when a Dubins or hybrid motion-primitive edge is
   valid.
6. Reject any edge sample that is outside the map, still unknown, or not
   traversable in `(x, y, theta)`.
7. Execute a full route if the goal is reachable; otherwise execute a short
   prefix toward the best frontier and replan.

## Requirements

Static plotting and exploration outputs:

```bash
python -m pip install numpy matplotlib opencv-python
```

Optional interactive viewer:

```bash
python -m pip install vtk
```

## Run

Generate the two-frustum terrain, `x-y-theta` traversability volume, and
synchronized XYZ path projection:

```bash
python generate_two_frustum_traversability.py --make-xytheta
```

Run the latest V-graph exploration planner:

```bash
python explore_xytheta_planning.py
```

Generate exploration animations and V-graph debug video:

```bash
python explore_xytheta_planning.py --animate
```

Open the optional VTK viewer:

```bash
python view_two_frustum_traversability_vtk.py
```

## Default Exploration Parameters

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `--sensor-radius` | `2.3` | XY cells revealed around the current pose |
| `--goal-reach-radius` | `1.0` | acceptable distance to the goal region |
| `--execute-spatial-steps` | `7` | spatial steps executed before replanning to a frontier |
| `--frontier-candidates` | `60` | frontier targets considered each round |
| `--frontier-goal-weight` | `3.0` | bias toward frontiers closer to the real goal |
| `--vehicle-min-turn-radius` | `0.8` | minimum turning radius for edge validation |
| `--vehicle-edge-sample-step` | `0.18` | sampling step for kinematic edge checks |
| `--vehicle-edge-max-expansions` | `1200` | hybrid edge-search expansion limit |

## Validation

Run syntax checks:

```bash
python -m py_compile generate_two_frustum_traversability.py
python -m py_compile explore_xytheta_planning.py
python -m py_compile view_two_frustum_traversability_vtk.py
```
