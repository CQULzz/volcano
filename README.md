# Volcano Frustum Traversability

Python scripts for building smooth frustum terrain scenes and visualizing
directional traversability in `x-y-theta` space.

## Main Two-Frustum Scene

Generate the two-platform terrain, the `x-y-theta` traversability volume, and
the synchronized `x-y-z` path projection:

```bash
python3 draw_volcano_platform.py --make-xytheta
```

Open Matplotlib windows for manual rotation:

```bash
python3 draw_volcano_platform.py --make-xytheta --show
```

Open the GPU-backed VTK viewer:

```bash
python3 vtk_xytheta_viewer.py
```

## Legacy Single-Frustum Scene

The previous single-platform version is kept in:

```text
legacy_single_frustum/
```

Run it with:

```bash
python3 legacy_single_frustum/draw_volcano_platform.py --make-xytheta
```

## Notes

- A* path search runs in the 3D `x-y-theta` traversability array.
- `theta` represents the movement heading.
- `--xytheta-heading-tolerance` controls how strictly movement direction must
  match `theta`.
- The synchronized `x-y-z` red path is projected directly from the `x-y` points
  in the `x-y-theta` path using `z = terrain_height(x, y)`.
