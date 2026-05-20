#!/usr/bin/env python3
"""Legacy single-frustum terrain and X-Y-Theta traversability drawing script."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import math
from pathlib import Path

import numpy as np


DEFAULT_CENTER = (0.0, 0.0)
DEFAULT_BASE_RADIUS = 4.0
DEFAULT_TOP_RADIUS = 1.25
DEFAULT_HEIGHT = 3.2
DEFAULT_BASE_BLEND = 0.55
DEFAULT_TOP_BLEND = 0.40
DEFAULT_PLANE_HALF_EXTENT = 5.8

DEFAULT_SURFACE_COLOR = "#aeb6bd"
DEFAULT_EDGE_COLOR = "#7f878f"
DEFAULT_EDGE_WIDTH = 0.045
DEFAULT_SURFACE_SAMPLES = 220

DEFAULT_TRAVERSABILITY_THRESHOLD = 0.8
DEFAULT_XYTHETA_GRID_SIZE = 60
DEFAULT_XYTHETA_THETA_SAMPLES = 72
DEFAULT_TRAVERSABLE_COLOR = "#62b978"
DEFAULT_TRAVERSABLE_ALPHA = 0.14
DEFAULT_UNTRAVERSABLE_COLOR = "#e05249"
DEFAULT_UNTRAVERSABLE_ALPHA = 0.68
DEFAULT_PATH_COLOR = "#d92525"
DEFAULT_PATH_WIDTH = 5.0
DEFAULT_HEADING_TOLERANCE = 25.0


@dataclass(frozen=True)
class FrustumSpec:
    center: tuple[float, float]
    base_radius: float
    top_radius: float
    height: float
    base_blend: float
    top_blend: float


def quintic_transition(t: np.ndarray, z0: float, dz0: float, z1: float, dz1: float) -> np.ndarray:
    a = z1 - z0 - dz0
    b = dz1 - dz0
    c3 = 10.0 * a - 4.0 * b
    c4 = -15.0 * a + 7.0 * b
    c5 = 6.0 * a - 3.0 * b
    return z0 + dz0 * t + c3 * t**3 + c4 * t**4 + c5 * t**5


def quintic_transition_derivative(t: np.ndarray, z0: float, dz0: float, z1: float, dz1: float) -> np.ndarray:
    a = z1 - z0 - dz0
    b = dz1 - dz0
    c3 = 10.0 * a - 4.0 * b
    c4 = -15.0 * a + 7.0 * b
    c5 = 6.0 * a - 3.0 * b
    return dz0 + 3.0 * c3 * t**2 + 4.0 * c4 * t**3 + 5.0 * c5 * t**4


def frustum_height_profile(radius: np.ndarray, spec: FrustumSpec) -> np.ndarray:
    cone_width = spec.base_radius - spec.top_radius
    linear_slope = -spec.height / cone_width
    z = np.zeros_like(radius, dtype=float)

    top_mask = radius <= spec.top_radius
    z[top_mask] = spec.height

    side_start = spec.top_radius + spec.top_blend
    side_end = spec.base_radius - spec.base_blend

    if spec.top_blend > 0:
        mask = (radius > spec.top_radius) & (radius < side_start)
        t = (radius[mask] - spec.top_radius) / spec.top_blend
        z1 = spec.height * (spec.base_radius - side_start) / cone_width
        dz1 = linear_slope * spec.top_blend
        z[mask] = quintic_transition(t, spec.height, 0.0, z1, dz1)

    side_mask = (radius >= side_start) & (radius < side_end)
    z[side_mask] = spec.height * (spec.base_radius - radius[side_mask]) / cone_width

    if spec.base_blend > 0:
        mask = (radius >= side_end) & (radius < spec.base_radius)
        t = (radius[mask] - side_end) / spec.base_blend
        z0 = spec.height * spec.base_blend / cone_width
        dz0 = linear_slope * spec.base_blend
        z[mask] = quintic_transition(t, z0, dz0, 0.0, 0.0)

    return z


def frustum_radial_slope(radius: np.ndarray, spec: FrustumSpec) -> np.ndarray:
    cone_width = spec.base_radius - spec.top_radius
    linear_slope = -spec.height / cone_width
    slope = np.zeros_like(radius, dtype=float)

    side_start = spec.top_radius + spec.top_blend
    side_end = spec.base_radius - spec.base_blend

    if spec.top_blend > 0:
        mask = (radius > spec.top_radius) & (radius < side_start)
        t = (radius[mask] - spec.top_radius) / spec.top_blend
        z1 = spec.height * (spec.base_radius - side_start) / cone_width
        dz1 = linear_slope * spec.top_blend
        slope[mask] = quintic_transition_derivative(t, spec.height, 0.0, z1, dz1) / spec.top_blend

    side_mask = (radius >= side_start) & (radius < side_end)
    slope[side_mask] = linear_slope

    if spec.base_blend > 0:
        mask = (radius >= side_end) & (radius < spec.base_radius)
        t = (radius[mask] - side_end) / spec.base_blend
        z0 = spec.height * spec.base_blend / cone_width
        dz0 = linear_slope * spec.base_blend
        slope[mask] = quintic_transition_derivative(t, z0, dz0, 0.0, 0.0) / spec.base_blend

    return slope


def default_frustum() -> FrustumSpec:
    return FrustumSpec(
        DEFAULT_CENTER,
        DEFAULT_BASE_RADIUS,
        DEFAULT_TOP_RADIUS,
        DEFAULT_HEIGHT,
        DEFAULT_BASE_BLEND,
        DEFAULT_TOP_BLEND,
    )


def validate_frustum(spec: FrustumSpec, plane_half_extent: float) -> None:
    if plane_half_extent <= 0:
        raise ValueError("--plane-half-extent must be greater than 0.")
    if spec.base_radius <= 0 or spec.top_radius <= 0:
        raise ValueError("Radii must be greater than 0.")
    if spec.top_radius >= spec.base_radius:
        raise ValueError("--top-radius must be smaller than --base-radius.")
    if spec.height <= 0:
        raise ValueError("--height must be greater than 0.")
    if spec.base_blend < 0 or spec.top_blend < 0:
        raise ValueError("Blend widths must be greater than or equal to 0.")
    if spec.base_blend + spec.top_blend >= spec.base_radius - spec.top_radius:
        raise ValueError("--base-blend + --top-blend must be smaller than base_radius - top_radius.")
    cx, cy = spec.center
    if abs(cx) + spec.base_radius > plane_half_extent or abs(cy) + spec.base_radius > plane_half_extent:
        raise ValueError("The frustum does not fit inside --plane-half-extent.")


def terrain_height_gradient(
    x: np.ndarray,
    y: np.ndarray,
    spec: FrustumSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = x - spec.center[0]
    dy = y - spec.center[1]
    radius = np.hypot(dx, dy)
    z = frustum_height_profile(radius, spec)
    radial_slope = frustum_radial_slope(radius, spec)

    safe_radius = np.where(radius > 1e-12, radius, 1.0)
    dz_dx = radial_slope * dx / safe_radius
    dz_dy = radial_slope * dy / safe_radius
    dz_dx = np.where(radius > 1e-12, dz_dx, 0.0)
    dz_dy = np.where(radius > 1e-12, dz_dy, 0.0)
    return z, dz_dx, dz_dy


def terrain_height(x: np.ndarray, y: np.ndarray, spec: FrustumSpec) -> np.ndarray:
    return terrain_height_gradient(x, y, spec)[0]


def make_xytheta_state(
    spec: FrustumSpec,
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_edges = np.linspace(-plane_half_extent, plane_half_extent, grid_size + 1)
    y_edges = np.linspace(-plane_half_extent, plane_half_extent, grid_size + 1)
    theta_edges = np.linspace(0.0, 360.0, theta_samples + 1)

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])

    x_grid, y_grid = np.meshgrid(x_centers, y_centers, indexing="ij")
    _, dz_dx, dz_dy = terrain_height_gradient(x_grid, y_grid, spec)

    theta = np.deg2rad(theta_centers)
    heading_x = np.cos(theta)[None, None, :]
    heading_y = np.sin(theta)[None, None, :]
    derivative = np.abs(dz_dx[:, :, None] * heading_x + dz_dy[:, :, None] * heading_y)
    traversable = derivative <= threshold
    state = np.where(traversable, 1, 2).astype(np.uint8)
    return traversable, state, x_edges, y_edges, theta_edges


def angle_distance_degrees(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def nearest_traversable_index(
    traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    target: tuple[float, float, float],
) -> tuple[int, int, int]:
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])

    ix = int(np.argmin(np.abs(x_centers - target[0])))
    iy = int(np.argmin(np.abs(y_centers - target[1])))
    it = int(np.argmin(np.abs(((theta_centers - target[2] + 180.0) % 360.0) - 180.0)))
    if traversable[ix, iy, it]:
        return ix, iy, it

    indices = np.argwhere(traversable)
    if len(indices) == 0:
        raise ValueError("No traversable voxels exist for the current threshold.")
    dx = x_centers[indices[:, 0]] - target[0]
    dy = y_centers[indices[:, 1]] - target[1]
    dt = ((theta_centers[indices[:, 2]] - target[2] + 180.0) % 360.0) - 180.0
    score = dx * dx + dy * dy + (dt / 360.0) ** 2
    best = indices[int(np.argmin(score))]
    return int(best[0]), int(best[1]), int(best[2])


def find_traversable_path(
    traversable: np.ndarray,
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    theta_centers: np.ndarray,
    xy_spacing: float,
    theta_spacing: float,
    theta_weight: float,
    heading_tolerance: float,
) -> list[tuple[int, int, int]]:
    shape = traversable.shape
    g_score = np.full(shape, np.inf)
    visited = np.zeros(shape, dtype=bool)
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    neighbors = [
        (dx, dy, dt)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dt in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dt == 0)
    ]

    def step_cost(dx: int, dy: int, dt: int) -> float:
        return math.sqrt(
            (dx * xy_spacing) ** 2
            + (dy * xy_spacing) ** 2
            + (dt * theta_spacing * theta_weight) ** 2
        )

    def heuristic(node: tuple[int, int, int]) -> float:
        dx = (node[0] - goal[0]) * xy_spacing
        dy = (node[1] - goal[1]) * xy_spacing
        raw_dt = abs(node[2] - goal[2])
        dt = min(raw_dt, shape[2] - raw_dt) * theta_spacing * theta_weight
        return math.sqrt(dx * dx + dy * dy + dt * dt)

    g_score[start] = 0.0
    frontier: list[tuple[float, tuple[int, int, int]]] = [(heuristic(start), start)]

    while frontier:
        _, current = heapq.heappop(frontier)
        if visited[current]:
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        visited[current] = True
        for dx, dy, dt in neighbors:
            neighbor = (current[0] + dx, current[1] + dy, (current[2] + dt) % shape[2])
            if not (0 <= neighbor[0] < shape[0] and 0 <= neighbor[1] < shape[1]):
                continue

            if dx != 0 or dy != 0:
                movement_angle = math.degrees(math.atan2(dy, dx)) % 360.0
                current_heading = float(theta_centers[current[2]])
                next_heading = float(theta_centers[neighbor[2]])
                if (
                    angle_distance_degrees(movement_angle, current_heading) > heading_tolerance
                    or angle_distance_degrees(movement_angle, next_heading) > heading_tolerance
                ):
                    continue

            if not traversable[neighbor] or visited[neighbor]:
                continue

            candidate_score = g_score[current] + step_cost(dx, dy, dt)
            if candidate_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = candidate_score
                heapq.heappush(frontier, (candidate_score + heuristic(neighbor), neighbor))

    raise ValueError("Could not find a traversable path between the selected X-Y-Theta endpoints.")


def find_path_array(
    traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    path_start: tuple[float, float, float],
    path_goal: tuple[float, float, float],
    plane_half_extent: float,
    heading_tolerance: float,
) -> np.ndarray:
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    xy_spacing = x_edges[1] - x_edges[0]
    theta_spacing = theta_edges[1] - theta_edges[0]
    theta_weight = (2.0 * plane_half_extent) / 360.0

    start_index = nearest_traversable_index(traversable, x_edges, y_edges, theta_edges, path_start)
    goal_index = nearest_traversable_index(traversable, x_edges, y_edges, theta_edges, path_goal)
    path = find_traversable_path(
        traversable,
        start_index,
        goal_index,
        theta_centers,
        xy_spacing,
        theta_spacing,
        theta_weight,
        heading_tolerance,
    )
    return np.array(
        [(x_centers[ix], y_centers[iy], theta_centers[it]) for ix, iy, it in path],
        dtype=float,
    )


def draw_terrain(
    output: Path,
    spec: FrustumSpec,
    plane_half_extent: float,
    samples: int,
    surface_color: str,
    edge_color: str,
    edge_width: float,
    elevation: float,
    azimuth: float,
    show: bool,
    path_array: np.ndarray | None = None,
    path_color: str = DEFAULT_PATH_COLOR,
    path_width: float = DEFAULT_PATH_WIDTH,
    title: str = "Legacy Single Smooth Frustum Terrain",
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    xy = np.linspace(-plane_half_extent, plane_half_extent, samples)
    x_grid, y_grid = np.meshgrid(xy, xy, indexing="ij")
    z_grid = terrain_height(x_grid, y_grid, spec)

    fig = plt.figure(figsize=(9, 7.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        color=surface_color,
        edgecolor=edge_color,
        linewidth=edge_width,
        antialiased=True,
        shade=True,
    )

    if path_array is not None and len(path_array) > 0:
        z_path = terrain_height(path_array[:, 0], path_array[:, 1], spec)
        ax.plot(
            path_array[:, 0],
            path_array[:, 1],
            z_path,
            color=path_color,
            linewidth=path_width,
            solid_capstyle="round",
            zorder=10,
        )
        ax.scatter(
            [path_array[0, 0], path_array[-1, 0]],
            [path_array[0, 1], path_array[-1, 1]],
            [z_path[0], z_path[-1]],
            color=path_color,
            s=36,
            depthshade=False,
            zorder=11,
        )

    ax.set_title(title, pad=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim(-plane_half_extent, plane_half_extent)
    ax.set_ylim(-plane_half_extent, plane_half_extent)
    ax.set_zlim(0.0, spec.height * 1.18)
    ax.set_box_aspect((1.0, 1.0, spec.height / (2.0 * plane_half_extent)))
    ax.view_init(elev=elevation, azim=azimuth)
    ax.grid(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    if not show:
        plt.close(fig)


def draw_xytheta(
    output: Path,
    spec: FrustumSpec,
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
    draw_path: bool,
    path_start: tuple[float, float, float],
    path_goal: tuple[float, float, float],
    heading_tolerance: float,
    elevation: float,
    azimuth: float,
    show: bool,
) -> np.ndarray | None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    traversable, state, x_edges, y_edges, theta_edges = make_xytheta_state(
        spec,
        plane_half_extent,
        threshold,
        grid_size,
        theta_samples,
    )
    x_grid, y_grid, theta_grid = np.meshgrid(x_edges, y_edges, theta_edges, indexing="ij")

    fig = plt.figure(figsize=(9, 7.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(
        x_grid,
        y_grid,
        theta_grid,
        traversable,
        facecolors=to_rgba(DEFAULT_TRAVERSABLE_COLOR, DEFAULT_TRAVERSABLE_ALPHA),
        edgecolor="none",
        shade=True,
    )
    ax.voxels(
        x_grid,
        y_grid,
        theta_grid,
        state == 2,
        facecolors=to_rgba(DEFAULT_UNTRAVERSABLE_COLOR, DEFAULT_UNTRAVERSABLE_ALPHA),
        edgecolor="none",
        shade=True,
    )

    path_array = None
    if draw_path:
        path_array = find_path_array(
            traversable,
            x_edges,
            y_edges,
            theta_edges,
            path_start,
            path_goal,
            plane_half_extent,
            heading_tolerance,
        )
        ax.plot(
            path_array[:, 0],
            path_array[:, 1],
            path_array[:, 2],
            color=DEFAULT_PATH_COLOR,
            linewidth=DEFAULT_PATH_WIDTH,
            solid_capstyle="round",
            zorder=10,
        )
        ax.scatter(
            [path_array[0, 0], path_array[-1, 0]],
            [path_array[0, 1], path_array[-1, 1]],
            [path_array[0, 2], path_array[-1, 2]],
            color=DEFAULT_PATH_COLOR,
            s=36,
            depthshade=False,
            zorder=11,
        )

    ax.set_title(f"Legacy Single-Frustum X-Y-Theta Traversability (threshold={threshold:g})", pad=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Theta (deg)")
    ax.set_xlim(-plane_half_extent, plane_half_extent)
    ax.set_ylim(-plane_half_extent, plane_half_extent)
    ax.set_zlim(0.0, 360.0)
    ax.set_zticks([0, 90, 180, 270, 360])
    ax.set_box_aspect((1.0, 1.0, 1.18))
    ax.view_init(elev=elevation, azim=azimuth)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return path_array


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Legacy single-frustum terrain and traversability drawing script.")
    parser.add_argument("-o", "--output", type=Path, default=here / "single_frustum_terrain.png")
    parser.add_argument("--center", type=float, nargs=2, default=DEFAULT_CENTER, metavar=("X", "Y"))
    parser.add_argument("--base-radius", type=float, default=DEFAULT_BASE_RADIUS)
    parser.add_argument("--top-radius", type=float, default=DEFAULT_TOP_RADIUS)
    parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT)
    parser.add_argument("--base-blend", type=float, default=DEFAULT_BASE_BLEND)
    parser.add_argument("--top-blend", type=float, default=DEFAULT_TOP_BLEND)
    parser.add_argument("--plane-half-extent", type=float, default=DEFAULT_PLANE_HALF_EXTENT)
    parser.add_argument("--surface-color", default=DEFAULT_SURFACE_COLOR)
    parser.add_argument("--edge-color", default=DEFAULT_EDGE_COLOR)
    parser.add_argument("--edge-width", type=float, default=DEFAULT_EDGE_WIDTH)
    parser.add_argument("--surface-samples", type=int, default=DEFAULT_SURFACE_SAMPLES)
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--azimuth", type=float, default=-48.0)
    parser.add_argument("--show", action="store_true")

    parser.add_argument("--make-xytheta", action="store_true")
    parser.add_argument("--xytheta-output", type=Path, default=here / "single_frustum_xytheta_traversability.png")
    parser.add_argument("--xytheta-grid-size", type=int, default=DEFAULT_XYTHETA_GRID_SIZE)
    parser.add_argument("--xytheta-theta-samples", type=int, default=DEFAULT_XYTHETA_THETA_SAMPLES)
    parser.add_argument("--traversability-threshold", type=float, default=DEFAULT_TRAVERSABILITY_THRESHOLD)
    parser.add_argument("--no-xytheta-path", action="store_true")
    parser.add_argument("--xytheta-path-start", type=float, nargs=3, default=None, metavar=("X", "Y", "THETA"))
    parser.add_argument("--xytheta-path-goal", type=float, nargs=3, default=None, metavar=("X", "Y", "THETA"))
    parser.add_argument("--xytheta-heading-tolerance", type=float, default=DEFAULT_HEADING_TOLERANCE)
    parser.add_argument("--xytheta-elevation", type=float, default=24.0)
    parser.add_argument("--xytheta-azimuth", type=float, default=-58.0)
    parser.add_argument("--xyz-output", type=Path, default=here / "single_frustum_xyz_path_projection.png")
    parser.add_argument("--no-sync-xyz", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = FrustumSpec(
        tuple(args.center),
        args.base_radius,
        args.top_radius,
        args.height,
        args.base_blend,
        args.top_blend,
    )
    validate_frustum(spec, args.plane_half_extent)
    if args.surface_samples < 20:
        raise ValueError("--surface-samples must be at least 20.")
    if args.xytheta_grid_size < 8:
        raise ValueError("--xytheta-grid-size must be at least 8.")
    if args.xytheta_theta_samples < 8:
        raise ValueError("--xytheta-theta-samples must be at least 8.")

    draw_terrain(
        args.output,
        spec,
        args.plane_half_extent,
        args.surface_samples,
        args.surface_color,
        args.edge_color,
        args.edge_width,
        args.elevation,
        args.azimuth,
        args.show,
    )
    print(f"Saved legacy single-frustum X-Y-Z terrain image: {args.output}")

    if args.make_xytheta:
        start = tuple(args.xytheta_path_start) if args.xytheta_path_start is not None else (
            spec.center[0] + spec.base_radius + 0.8,
            spec.center[1],
            90.0,
        )
        goal = tuple(args.xytheta_path_goal) if args.xytheta_path_goal is not None else (
            spec.center[0],
            spec.center[1],
            90.0,
        )
        path_array = draw_xytheta(
            args.xytheta_output,
            spec,
            args.plane_half_extent,
            args.traversability_threshold,
            args.xytheta_grid_size,
            args.xytheta_theta_samples,
            not args.no_xytheta_path,
            start,
            goal,
            args.xytheta_heading_tolerance,
            args.xytheta_elevation,
            args.xytheta_azimuth,
            args.show,
        )
        print(f"Saved legacy single-frustum X-Y-Theta image: {args.xytheta_output}")
        if not args.no_sync_xyz:
            draw_terrain(
                args.xyz_output,
                spec,
                args.plane_half_extent,
                args.surface_samples,
                args.surface_color,
                args.edge_color,
                args.edge_width,
                args.elevation,
                args.azimuth,
                args.show,
                path_array,
                title="Legacy Single-Frustum Synchronized X-Y-Z Path",
            )
            print(f"Saved legacy synchronized X-Y-Z path image: {args.xyz_output}")

    if args.show:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
