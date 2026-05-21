# Volcano Frustum Traversability

This repository contains Python tools for building smooth truncated-cone
terrain and visualizing heading-dependent traversability in `x-y-theta` space.
It started as a simple volcano-like platform drawing script and now includes a
two-platform scene, A* path search in a 3D traversability grid, synchronized
terrain projection, and an optional GPU-backed VTK viewer.

## Run Commands

Use these commands from the repository root:

```bash
# Generate all default static outputs.
python3 generate_two_frustum_traversability.py --make-xytheta

# Generate outputs and keep Matplotlib windows open for manual rotation.
python3 generate_two_frustum_traversability.py --make-xytheta --show

# Open the GPU-backed interactive X-Y-Theta viewer.
python3 view_two_frustum_traversability_vtk.py

# Run the preserved single-frustum version.
python3 legacy_single_frustum/generate_single_frustum_traversability.py --make-xytheta
```

Default two-frustum output files:

```text
two_frustum_terrain.png
two_frustum_xytheta_traversability.png
two_frustum_xyz_path_projection.png
```

## What This Project Does

The main script builds a large flat plane with two smooth frustums. Each
frustum has:

- a flat circular top platform
- a sloped side surface
- a smooth blend from top platform to slope
- a smooth blend from slope to the ground plane

The script then computes traversability for every `(x, y, theta)` state. Here,
`theta` is the travel heading. A state is traversable when the directional
height derivative along the heading is smaller than a threshold:

```text
abs(dz/dx * cos(theta) + dz/dy * sin(theta)) <= threshold
```

An A* planner searches inside this 3D boolean volume. The synchronized `x-y-z`
plot does not re-plan; it takes the `(x, y)` points from the `x-y-theta` path
and projects them onto the terrain with `z = terrain_height(x, y)`.

## Repository Layout

```text
.
├── generate_two_frustum_traversability.py      # Main two-frustum scene and static plots
├── view_two_frustum_traversability_vtk.py      # GPU-backed X-Y-Theta viewer
├── legacy_single_frustum/
│   ├── generate_single_frustum_traversability.py
│   └── README.md
├── README.md
└── .gitignore
```

Generated images and GIFs are ignored by git. Running the scripts will create
PNG outputs locally, but those files are intentionally not committed.

## Requirements

Required for the static Matplotlib workflow:

```bash
python3 -m pip install numpy matplotlib
```

Optional for the real-time GPU viewer:

```bash
python3 -m pip install vtk
```

## Quick Start

Clone the repository:

```bash
git clone git@github.com:CQULzz/volcano.git
cd volcano
```

Generate the default two-frustum terrain, the `x-y-theta` traversability volume,
and the synchronized `x-y-z` path projection:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta
```

Open Matplotlib windows so you can rotate the figures yourself:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta --show
```

Open the VTK GPU viewer:

```bash
python3 view_two_frustum_traversability_vtk.py
```

## Default Outputs

The main script writes these files by default:

```text
two_frustum_terrain.png
two_frustum_xytheta_traversability.png
two_frustum_xyz_path_projection.png
```

`two_frustum_terrain.png` shows the two smooth frustums on the large plane.

`two_frustum_xytheta_traversability.png` shows the `x-y-theta` traversability volume.
Green voxels are traversable and red voxels are not traversable. The red line is
the A* path.

`two_frustum_xyz_path_projection.png` shows the same A* path projected back onto the
actual `x-y-z` terrain surface.

## Two-Frustum Defaults

The default scene uses two non-overlapping platforms:

| Parameter | Left frustum | Right frustum |
| --- | ---: | ---: |
| center | `(-4.5, 0.0)` | `(4.5, 0.0)` |
| base radius | `2.6` | `2.2` |
| top radius | `0.9` | `0.75` |
| height | `2.4` | `2.0` |
| base blend | `0.45` | `0.4` |
| top blend | `0.35` | `0.3` |

The default plane half extent is `9.0`, so the full plane spans
`[-9, 9] x [-9, 9]`.

## Geometry Parameters

You can change the two frustums from the command line:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta \
  --left-center -4.5 0 \
  --right-center 4.5 0 \
  --left-base-radius 2.6 \
  --left-top-radius 0.9 \
  --left-height 2.4 \
  --right-base-radius 2.2 \
  --right-top-radius 0.75 \
  --right-height 2.0
```

Available geometry options:

```text
--left-center X Y
--right-center X Y
--left-base-radius VALUE
--left-top-radius VALUE
--left-height VALUE
--left-base-blend VALUE
--left-top-blend VALUE
--right-base-radius VALUE
--right-top-radius VALUE
--right-height VALUE
--right-base-blend VALUE
--right-top-blend VALUE
--plane-half-extent VALUE
```

The script rejects overlapping frustums. If the distance between centers is not
larger than the sum of the two base radii, it raises an error and asks you to
adjust the centers or radii.

## Terrain Rendering Resolution

The large ground plane and the frustum surfaces are controlled separately.
This keeps the flat plane lightweight while making the circular platforms and
slopes smoother.

```text
--surface-samples             flat ground-plane mesh resolution
--frustum-radial-samples      radial resolution for each frustum
--frustum-angular-samples     angular resolution for each frustum
```

The current defaults are:

```text
--surface-samples 90
--frustum-radial-samples 180
--frustum-angular-samples 240
```

For a smoother saved terrain image:

```bash
python3 generate_two_frustum_traversability.py \
  --frustum-radial-samples 260 \
  --frustum-angular-samples 360
```

For faster interactive Matplotlib rotation, reduce them:

```bash
python3 generate_two_frustum_traversability.py --show \
  --frustum-radial-samples 90 \
  --frustum-angular-samples 120
```

## Traversability Parameters

The most important traversability options are:

```text
--make-xytheta
--traversability-threshold VALUE
--xytheta-grid-size VALUE
--xytheta-theta-samples VALUE
--xytheta-heading-tolerance VALUE
```

`--traversability-threshold` controls the maximum allowed directional slope.
Smaller values make the terrain stricter. Larger values make more states
traversable.

`--xytheta-grid-size` controls the `x-y` resolution of the traversability
volume. Larger values make the A* grid more detailed but slower.

`--xytheta-theta-samples` controls the number of heading slices between
`0` and `360` degrees. The default is `360`, so each theta state is spaced by
`1` degree.

The A* planner uses heading-aligned XY motion primitives. It can rotate in
place between neighboring theta states, and each spatial move follows the
current theta with `cos(theta), sin(theta)`. With the default `360` theta
samples, the `1` degree theta state therefore has a `1` degree XY motion
primitive, the `2` degree state has a `2` degree primitive, and so on.

`--xytheta-heading-tolerance` is retained for command-line compatibility. The
current motion-primitive planner keeps spatial movement direction equal to the
state theta, so the spatial heading mismatch is zero up to floating-point
roundoff.

## Custom Start and Goal

By default, the path starts at the left platform top center and ends at the
right platform top center:

```text
start = (-4.5, 0.0, 0 deg)
goal  = ( 4.5, 0.0)
```

You can override them:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta \
  --xytheta-path-start -4.5 0 0 \
  --xytheta-path-goal 4.5 0
```

The start values are:

```text
X Y THETA_DEGREES
```

The goal only needs:

```text
X Y
```

For backwards compatibility, `--xytheta-path-goal X Y THETA_DEGREES` is still
accepted, but the final theta is ignored by the planner.

To compare both endpoint conventions in the same output images, use:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta \
  --xytheta-path-goal 4.5 0 0 \
  --compare-goal-theta
```

The strict `(x, y, theta)` path is red. The ignore-final-theta `(x, y)` path is
green. The comparison is drawn in both the `x-y-theta` volume image and the
synchronized `x-y-z` terrain image.

## VTK GPU Viewer

Open the interactive `x-y-theta` volume:

```bash
python3 view_two_frustum_traversability_vtk.py \
  --compare-goal-theta \
  --xytheta-path-goal 4.5 0 0
```

Open the interactive `x-y-z` terrain with the same red/green path comparison:

```bash
python3 view_two_frustum_traversability_vtk.py \
  --space xyz \
  --compare-goal-theta \
  --xytheta-path-goal 4.5 0 0
```

The VTK viewer uses the same terrain and traversability logic as the static
Matplotlib script, but renders the volume through VTK.

```bash
python3 view_two_frustum_traversability_vtk.py
```

Useful opacity options:

```bash
python3 view_two_frustum_traversability_vtk.py \
  --traversable-alpha 0.04 \
  --untraversable-alpha 0.85
```

If the green traversable volume blocks the view, lower `--traversable-alpha`.
If the red untraversable regions are too faint, increase
`--untraversable-alpha`.

## Legacy Single-Frustum Version

The earlier single-platform version is preserved in:

```text
legacy_single_frustum/
```

Run it from the repository root:

```bash
python3 legacy_single_frustum/generate_single_frustum_traversability.py --make-xytheta
```

## Validation Commands

Run syntax checks:

```bash
python3 -m py_compile generate_two_frustum_traversability.py
python3 -m py_compile view_two_frustum_traversability_vtk.py
python3 -m py_compile legacy_single_frustum/generate_single_frustum_traversability.py
```

Generate the default static outputs:

```bash
python3 generate_two_frustum_traversability.py --make-xytheta
```

## Notes on Matplotlib Performance

Matplotlib 3D rendering is CPU based and can be slow when dragging dense 3D
surfaces or voxel plots. For smoother interactive rotation, use the VTK viewer
for `x-y-theta`, or lower the rendering resolution parameters when using
Matplotlib with `--show`.
