#!/usr/bin/env python3
"""Draw and analyze a two-platform smooth frustum terrain."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import math
from pathlib import Path

import numpy as np


DEFAULT_LEFT_CENTER = (-4.5, 0.0)
DEFAULT_LEFT_BASE_RADIUS = 2.6
DEFAULT_LEFT_TOP_RADIUS = 0.9
DEFAULT_LEFT_HEIGHT = 2.4
DEFAULT_LEFT_BASE_BLEND = 0.45
DEFAULT_LEFT_TOP_BLEND = 0.35

DEFAULT_RIGHT_CENTER = (4.5, 0.0)
DEFAULT_RIGHT_BASE_RADIUS = 2.2
DEFAULT_RIGHT_TOP_RADIUS = 0.75
DEFAULT_RIGHT_HEIGHT = 2.0
DEFAULT_RIGHT_BASE_BLEND = 0.4
DEFAULT_RIGHT_TOP_BLEND = 0.3

DEFAULT_PLANE_HALF_EXTENT = 9.0
DEFAULT_SURFACE_COLOR = "#b8c0c8"
DEFAULT_EDGE_COLOR = "#7f878f"
DEFAULT_EDGE_WIDTH = 0.04
DEFAULT_SURFACE_SAMPLES = 90
DEFAULT_FRUSTUM_RADIAL_SAMPLES = 180
DEFAULT_FRUSTUM_ANGULAR_SAMPLES = 240

DEFAULT_TRAVERSABILITY_THRESHOLD = 0.8
DEFAULT_XYTHETA_GRID_SIZE = 52
DEFAULT_XYTHETA_THETA_SAMPLES = 72
DEFAULT_XYTHETA_COLOR = "#62b978"
DEFAULT_XYTHETA_ALPHA = 0.14
DEFAULT_XYTHETA_UNTRAVERSABLE_COLOR = "#e05249"
DEFAULT_XYTHETA_UNTRAVERSABLE_ALPHA = 0.68
DEFAULT_XYTHETA_PATH_COLOR = "#d92525"
DEFAULT_XYTHETA_PATH_WIDTH = 6.0
DEFAULT_XYTHETA_HEADING_TOLERANCE = 25.0
DEFAULT_XYZ_PATH_OUTPUT = "two_frustum_xyz_path_projection.png"
HEADING_EPSILON = 1e-9


@dataclass(frozen=True)
class ConeSpec:
    center: tuple[float, float]
    base_radius: float
    top_radius: float
    height: float
    base_blend: float
    top_blend: float


def quintic_transition(t: np.ndarray, z0: float, dz0: float, z1: float, dz1: float) -> np.ndarray:
    """Blend two curve segments with matching first and second derivatives."""
    a = z1 - z0 - dz0
    b = dz1 - dz0
    c3 = 10.0 * a - 4.0 * b
    c4 = -15.0 * a + 7.0 * b
    c5 = 6.0 * a - 3.0 * b
    return z0 + dz0 * t + c3 * t**3 + c4 * t**4 + c5 * t**5


def quintic_transition_derivative(t: np.ndarray, z0: float, dz0: float, z1: float, dz1: float) -> np.ndarray:
    """Derivative of quintic_transition with respect to normalized t."""
    a = z1 - z0 - dz0
    b = dz1 - dz0
    c3 = 10.0 * a - 4.0 * b
    c4 = -15.0 * a + 7.0 * b
    c5 = 6.0 * a - 3.0 * b
    return dz0 + 3.0 * c3 * t**2 + 4.0 * c4 * t**3 + 5.0 * c5 * t**4


def frustum_height_profile(
    radius: np.ndarray,
    base_radius: float,
    top_radius: float,
    height: float,
    base_blend: float,
    top_blend: float,
) -> np.ndarray:
    """Return a radial height profile with smooth top and ground transitions."""
    cone_width = base_radius - top_radius
    linear_slope = -height / cone_width
    z = np.zeros_like(radius, dtype=float)

    top_mask = radius <= top_radius
    z[top_mask] = height

    side_start = top_radius + top_blend
    side_end = base_radius - base_blend

    if top_blend > 0:
        top_blend_mask = (radius > top_radius) & (radius < side_start)
        t = (radius[top_blend_mask] - top_radius) / top_blend
        z1 = height * (base_radius - side_start) / cone_width
        dz1 = linear_slope * top_blend
        z[top_blend_mask] = quintic_transition(t, height, 0.0, z1, dz1)

    side_mask = (radius >= side_start) & (radius < side_end)
    z[side_mask] = height * (base_radius - radius[side_mask]) / cone_width

    if base_blend > 0:
        base_blend_mask = (radius >= side_end) & (radius < base_radius)
        t = (radius[base_blend_mask] - side_end) / base_blend
        z0 = height * base_blend / cone_width
        dz0 = linear_slope * base_blend
        z[base_blend_mask] = quintic_transition(t, z0, dz0, 0.0, 0.0)

    return z


def frustum_radial_slope(
    radius: np.ndarray,
    base_radius: float,
    top_radius: float,
    height: float,
    base_blend: float,
    top_blend: float,
) -> np.ndarray:
    """Return dz/dr for the radial height profile."""
    cone_width = base_radius - top_radius
    linear_slope = -height / cone_width
    slope = np.zeros_like(radius, dtype=float)

    side_start = top_radius + top_blend
    side_end = base_radius - base_blend

    if top_blend > 0:
        top_blend_mask = (radius > top_radius) & (radius < side_start)
        t = (radius[top_blend_mask] - top_radius) / top_blend
        z1 = height * (base_radius - side_start) / cone_width
        dz1 = linear_slope * top_blend
        slope[top_blend_mask] = quintic_transition_derivative(t, height, 0.0, z1, dz1) / top_blend

    side_mask = (radius >= side_start) & (radius < side_end)
    slope[side_mask] = linear_slope

    if base_blend > 0:
        base_blend_mask = (radius >= side_end) & (radius < base_radius)
        t = (radius[base_blend_mask] - side_end) / base_blend
        z0 = height * base_blend / cone_width
        dz0 = linear_slope * base_blend
        slope[base_blend_mask] = quintic_transition_derivative(t, z0, dz0, 0.0, 0.0) / base_blend

    return slope


def validate_cone(cone: ConeSpec, label: str) -> None:
    if cone.base_radius <= 0:
        raise ValueError(f"{label} base radius must be greater than 0.")
    if cone.top_radius <= 0:
        raise ValueError(f"{label} top radius must be greater than 0.")
    if cone.height <= 0:
        raise ValueError(f"{label} height must be greater than 0.")
    if cone.top_radius >= cone.base_radius:
        raise ValueError(f"{label} top radius must be smaller than base radius.")
    if cone.base_blend < 0:
        raise ValueError(f"{label} base blend must be greater than or equal to 0.")
    if cone.top_blend < 0:
        raise ValueError(f"{label} top blend must be greater than or equal to 0.")
    if cone.base_blend + cone.top_blend >= cone.base_radius - cone.top_radius:
        raise ValueError(f"{label} base blend + top blend must be smaller than base_radius - top_radius.")


def validate_scene(cones: tuple[ConeSpec, ConeSpec], plane_half_extent: float) -> None:
    if plane_half_extent <= 0:
        raise ValueError("--plane-half-extent must be greater than 0.")

    for index, cone in enumerate(cones):
        label = "left cone" if index == 0 else "right cone"
        validate_cone(cone, label)
        cx, cy = cone.center
        if abs(cx) + cone.base_radius > plane_half_extent or abs(cy) + cone.base_radius > plane_half_extent:
            raise ValueError(f"{label} does not fit inside --plane-half-extent.")

    left, right = cones
    center_distance = math.hypot(left.center[0] - right.center[0], left.center[1] - right.center[1])
    min_distance = left.base_radius + right.base_radius
    if center_distance <= min_distance:
        raise ValueError(
            "Cones overlap. Increase center distance or reduce base radii; "
            f"distance={center_distance:.3f}, required>{min_distance:.3f}."
        )


def default_cones() -> tuple[ConeSpec, ConeSpec]:
    return (
        ConeSpec(
            DEFAULT_LEFT_CENTER,
            DEFAULT_LEFT_BASE_RADIUS,
            DEFAULT_LEFT_TOP_RADIUS,
            DEFAULT_LEFT_HEIGHT,
            DEFAULT_LEFT_BASE_BLEND,
            DEFAULT_LEFT_TOP_BLEND,
        ),
        ConeSpec(
            DEFAULT_RIGHT_CENTER,
            DEFAULT_RIGHT_BASE_RADIUS,
            DEFAULT_RIGHT_TOP_RADIUS,
            DEFAULT_RIGHT_HEIGHT,
            DEFAULT_RIGHT_BASE_BLEND,
            DEFAULT_RIGHT_TOP_BLEND,
        ),
    )


def cone_height_gradient(
    x: np.ndarray,
    y: np.ndarray,
    cone: ConeSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx = x - cone.center[0]
    dy = y - cone.center[1]
    radius = np.hypot(dx, dy)
    mask = radius <= cone.base_radius

    z = frustum_height_profile(
        radius,
        cone.base_radius,
        cone.top_radius,
        cone.height,
        cone.base_blend,
        cone.top_blend,
    )
    slope = frustum_radial_slope(
        radius,
        cone.base_radius,
        cone.top_radius,
        cone.height,
        cone.base_blend,
        cone.top_blend,
    )

    z = np.where(mask, z, 0.0)
    safe_radius = np.where(radius > 0.0, radius, 1.0)
    dz_dx = np.where(mask, slope * dx / safe_radius, 0.0)
    dz_dy = np.where(mask, slope * dy / safe_radius, 0.0)
    dz_dx[radius == 0.0] = 0.0
    dz_dy[radius == 0.0] = 0.0
    return z, dz_dx, dz_dy, mask


def scene_height_gradient(
    x: np.ndarray,
    y: np.ndarray,
    cones: tuple[ConeSpec, ConeSpec],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.zeros_like(x, dtype=float)
    dz_dx = np.zeros_like(x, dtype=float)
    dz_dy = np.zeros_like(x, dtype=float)

    for cone in cones:
        cone_z, cone_dz_dx, cone_dz_dy, mask = cone_height_gradient(x, y, cone)
        z[mask] = cone_z[mask]
        dz_dx[mask] = cone_dz_dx[mask]
        dz_dy[mask] = cone_dz_dy[mask]

    return z, dz_dx, dz_dy


def scene_height(x: np.ndarray, y: np.ndarray, cones: tuple[ConeSpec, ConeSpec]) -> np.ndarray:
    z, _, _ = scene_height_gradient(x, y, cones)
    return z


def make_xytheta_state(
    cones: tuple[ConeSpec, ConeSpec],
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_edges = np.linspace(-plane_half_extent, plane_half_extent, grid_size + 1)
    y_edges = np.linspace(-plane_half_extent, plane_half_extent, grid_size + 1)
    theta_spacing = 360.0 / theta_samples
    theta_edges = np.linspace(-0.5 * theta_spacing, 360.0 - 0.5 * theta_spacing, theta_samples + 1)

    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])

    x, y = np.meshgrid(x_centers, y_centers, indexing="ij")
    _, dz_dx, dz_dy = scene_height_gradient(x, y, cones)

    theta_rad = np.radians(theta_centers)
    derivative = np.abs(
        dz_dx[:, :, None] * np.cos(theta_rad)[None, None, :]
        + dz_dy[:, :, None] * np.sin(theta_rad)[None, None, :]
    )
    traversable = derivative <= threshold
    state = np.where(traversable, 1, 2).astype(np.uint8)
    return traversable, state, x_edges, y_edges, theta_edges


def nearest_center_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


def nearest_traversable_index(
    traversable: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
    point: tuple[float, float, float],
    theta_weight: float,
) -> tuple[int, int, int]:
    ix = nearest_center_index(x_centers, point[0])
    iy = nearest_center_index(y_centers, point[1])
    it = nearest_center_index(theta_centers, point[2])
    if traversable[ix, iy, it]:
        return ix, iy, it

    indices = np.argwhere(traversable)
    if indices.size == 0:
        raise ValueError("No traversable voxels exist for the current threshold.")

    dx = x_centers[indices[:, 0]] - point[0]
    dy = y_centers[indices[:, 1]] - point[1]
    dt = (theta_centers[indices[:, 2]] - point[2]) * theta_weight
    nearest = indices[int(np.argmin(dx * dx + dy * dy + dt * dt))]
    return int(nearest[0]), int(nearest[1]), int(nearest[2])


def angle_distance_degrees(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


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
            if not (
                0 <= neighbor[0] < shape[0]
                and 0 <= neighbor[1] < shape[1]
            ):
                continue

            if dx != 0 or dy != 0:
                movement_angle = math.degrees(math.atan2(dy, dx)) % 360.0
                current_heading = float(theta_centers[current[2]])
                next_heading = float(theta_centers[neighbor[2]])
                if (
                    angle_distance_degrees(movement_angle, current_heading) > heading_tolerance + HEADING_EPSILON
                    or angle_distance_degrees(movement_angle, next_heading) > heading_tolerance + HEADING_EPSILON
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
    start_index = nearest_traversable_index(
        traversable,
        x_centers,
        y_centers,
        theta_centers,
        path_start,
        theta_weight,
    )
    goal_index = nearest_traversable_index(
        traversable,
        x_centers,
        y_centers,
        theta_centers,
        path_goal,
        theta_weight,
    )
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
    return np.array([[x_centers[i], y_centers[j], theta_centers[k]] for i, j, k in path])


def frustum_surface_mesh(
    cone: ConeSpec,
    radial_samples: int,
    angular_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = np.linspace(0.0, cone.base_radius, radial_samples)
    angle = np.linspace(0.0, 2.0 * math.pi, angular_samples + 1)
    r_grid, angle_grid = np.meshgrid(radius, angle, indexing="ij")
    x = cone.center[0] + r_grid * np.cos(angle_grid)
    y = cone.center[1] + r_grid * np.sin(angle_grid)
    z = frustum_height_profile(
        r_grid,
        cone.base_radius,
        cone.top_radius,
        cone.height,
        cone.base_blend,
        cone.top_blend,
    )
    return x, y, z


def draw_scene_terrain(
    output: Path,
    cones: tuple[ConeSpec, ConeSpec],
    plane_half_extent: float,
    surface_samples: int,
    frustum_radial_samples: int,
    frustum_angular_samples: int,
    surface_color: str,
    edge_color: str,
    edge_width: float,
    elevation: float,
    azimuth: float,
    show: bool,
    path_array: np.ndarray | None = None,
    path_color: str = DEFAULT_XYTHETA_PATH_COLOR,
    path_width: float = DEFAULT_XYTHETA_PATH_WIDTH,
    title: str = "Two Smooth Frustums on a Large Plane",
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    axis = np.linspace(-plane_half_extent, plane_half_extent, surface_samples)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    z = np.zeros_like(x)
    max_height = max(cone.height for cone in cones)

    fig = plt.figure(figsize=(9, 7.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.plot_surface(
        x,
        y,
        z,
        color=surface_color,
        edgecolor=edge_color,
        linewidth=edge_width,
        antialiased=True,
        alpha=0.64,
        rstride=1,
        cstride=1,
        zorder=1,
    )
    for cone in cones:
        cone_x, cone_y, cone_z = frustum_surface_mesh(
            cone,
            frustum_radial_samples,
            frustum_angular_samples,
        )
        ax.plot_surface(
            cone_x,
            cone_y,
            cone_z,
            color=surface_color,
            edgecolor=edge_color,
            linewidth=edge_width * 0.65,
            antialiased=True,
            alpha=0.96,
            rstride=1,
            cstride=1,
            zorder=2,
        )

    if path_array is not None and len(path_array) > 0:
        path_x = path_array[:, 0]
        path_y = path_array[:, 1]
        path_z = scene_height(path_x, path_y, cones)
        ax.plot(
            path_x,
            path_y,
            path_z,
            color=path_color,
            linewidth=max(2.0, path_width * 0.65),
            solid_capstyle="round",
            zorder=10,
        )
        ax.scatter(
            [path_x[0], path_x[-1]],
            [path_y[0], path_y[-1]],
            [path_z[0], path_z[-1]],
            color=path_color,
            s=42,
            depthshade=False,
            zorder=11,
        )

    ax.set_title(title, pad=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim(-plane_half_extent, plane_half_extent)
    ax.set_ylim(-plane_half_extent, plane_half_extent)
    ax.set_zlim(0.0, max_height * 1.18)
    ax.set_box_aspect((1.0, 1.0, max_height / (2.0 * plane_half_extent)))
    ax.view_init(elev=elevation, azim=azimuth)
    ax.grid(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    if not show:
        plt.close(fig)


def draw_xytheta_traversability_volume(
    output: Path,
    cones: tuple[ConeSpec, ConeSpec],
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
    color: str,
    alpha: float,
    untraversable_color: str,
    untraversable_alpha: float,
    draw_path: bool,
    path_start: tuple[float, float, float],
    path_goal: tuple[float, float, float],
    path_color: str,
    path_width: float,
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
        cones,
        plane_half_extent,
        threshold,
        grid_size,
        theta_samples,
    )
    untraversable = state == 2
    x_grid, y_grid, theta_grid = np.meshgrid(x_edges, y_edges, theta_edges, indexing="ij")

    fig = plt.figure(figsize=(9, 7.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(
        x_grid,
        y_grid,
        theta_grid,
        traversable,
        facecolors=to_rgba(color, alpha),
        edgecolor="none",
        shade=True,
    )
    ax.voxels(
        x_grid,
        y_grid,
        theta_grid,
        untraversable,
        facecolors=to_rgba(untraversable_color, untraversable_alpha),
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
            color=path_color,
            linewidth=path_width,
            solid_capstyle="round",
            zorder=10,
        )
        ax.scatter(
            [path_array[0, 0], path_array[-1, 0]],
            [path_array[0, 1], path_array[-1, 1]],
            [path_array[0, 2], path_array[-1, 2]],
            color=path_color,
            s=36,
            depthshade=False,
            zorder=11,
        )

    ax.set_title(f"Traversable Volume in X-Y-Theta (threshold={threshold:g})", pad=14)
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


def build_cones_from_args(args: argparse.Namespace) -> tuple[ConeSpec, ConeSpec]:
    return (
        ConeSpec(
            tuple(args.left_center),
            args.left_base_radius,
            args.left_top_radius,
            args.left_height,
            args.left_base_blend,
            args.left_top_blend,
        ),
        ConeSpec(
            tuple(args.right_center),
            args.right_base_radius,
            args.right_top_radius,
            args.right_height,
            args.right_base_blend,
            args.right_top_blend,
        ),
    )


def parse_args() -> argparse.Namespace:
    default_output = Path(__file__).with_name("two_frustum_terrain.png")
    default_xytheta_output = Path(__file__).with_name("two_frustum_xytheta_traversability.png")
    default_xyz_path_output = Path(__file__).with_name(DEFAULT_XYZ_PATH_OUTPUT)
    parser = argparse.ArgumentParser(description="Draw a two-frustum terrain and traversability maps.")
    parser.add_argument("-o", "--output", type=Path, default=default_output, help="Base X-Y-Z terrain image path.")

    parser.add_argument("--left-center", type=float, nargs=2, default=DEFAULT_LEFT_CENTER, metavar=("X", "Y"))
    parser.add_argument("--right-center", type=float, nargs=2, default=DEFAULT_RIGHT_CENTER, metavar=("X", "Y"))
    parser.add_argument("--left-base-radius", type=float, default=DEFAULT_LEFT_BASE_RADIUS)
    parser.add_argument("--left-top-radius", type=float, default=DEFAULT_LEFT_TOP_RADIUS)
    parser.add_argument("--left-height", type=float, default=DEFAULT_LEFT_HEIGHT)
    parser.add_argument("--left-base-blend", type=float, default=DEFAULT_LEFT_BASE_BLEND)
    parser.add_argument("--left-top-blend", type=float, default=DEFAULT_LEFT_TOP_BLEND)
    parser.add_argument("--right-base-radius", type=float, default=DEFAULT_RIGHT_BASE_RADIUS)
    parser.add_argument("--right-top-radius", type=float, default=DEFAULT_RIGHT_TOP_RADIUS)
    parser.add_argument("--right-height", type=float, default=DEFAULT_RIGHT_HEIGHT)
    parser.add_argument("--right-base-blend", type=float, default=DEFAULT_RIGHT_BASE_BLEND)
    parser.add_argument("--right-top-blend", type=float, default=DEFAULT_RIGHT_TOP_BLEND)
    parser.add_argument("--plane-half-extent", type=float, default=DEFAULT_PLANE_HALF_EXTENT)

    parser.add_argument("--surface-color", default=DEFAULT_SURFACE_COLOR)
    parser.add_argument("--edge-color", default=DEFAULT_EDGE_COLOR)
    parser.add_argument("--edge-width", type=float, default=DEFAULT_EDGE_WIDTH)
    parser.add_argument("--surface-samples", type=int, default=DEFAULT_SURFACE_SAMPLES)
    parser.add_argument("--frustum-radial-samples", type=int, default=DEFAULT_FRUSTUM_RADIAL_SAMPLES)
    parser.add_argument("--frustum-angular-samples", type=int, default=DEFAULT_FRUSTUM_ANGULAR_SAMPLES)
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--azimuth", type=float, default=-48.0)

    parser.add_argument("--make-xytheta", action="store_true", help="Create a static X-Y-Theta traversability volume.")
    parser.add_argument("--xytheta-output", type=Path, default=default_xytheta_output)
    parser.add_argument("--xytheta-grid-size", type=int, default=DEFAULT_XYTHETA_GRID_SIZE)
    parser.add_argument("--xytheta-theta-samples", type=int, default=DEFAULT_XYTHETA_THETA_SAMPLES)
    parser.add_argument("--xytheta-color", default=DEFAULT_XYTHETA_COLOR)
    parser.add_argument("--xytheta-alpha", type=float, default=DEFAULT_XYTHETA_ALPHA)
    parser.add_argument("--xytheta-untraversable-color", default=DEFAULT_XYTHETA_UNTRAVERSABLE_COLOR)
    parser.add_argument("--xytheta-untraversable-alpha", type=float, default=DEFAULT_XYTHETA_UNTRAVERSABLE_ALPHA)
    parser.add_argument("--no-xytheta-path", action="store_true")
    parser.add_argument("--xytheta-path-start", type=float, nargs=3, default=None, metavar=("X", "Y", "THETA"))
    parser.add_argument("--xytheta-path-goal", type=float, nargs=3, default=None, metavar=("X", "Y", "THETA"))
    parser.add_argument("--xytheta-path-color", default=DEFAULT_XYTHETA_PATH_COLOR)
    parser.add_argument("--xytheta-path-width", type=float, default=DEFAULT_XYTHETA_PATH_WIDTH)
    parser.add_argument("--xytheta-heading-tolerance", type=float, default=DEFAULT_XYTHETA_HEADING_TOLERANCE)
    parser.add_argument("--xytheta-elevation", type=float, default=24.0)
    parser.add_argument("--xytheta-azimuth", type=float, default=-58.0)
    parser.add_argument("--traversability-threshold", type=float, default=DEFAULT_TRAVERSABILITY_THRESHOLD)

    parser.add_argument("--xyz-output", type=Path, default=default_xyz_path_output)
    parser.add_argument("--no-sync-xyz", action="store_true")
    parser.add_argument("--xyz-elevation", type=float, default=26.0)
    parser.add_argument("--xyz-azimuth", type=float, default=-52.0)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace, cones: tuple[ConeSpec, ConeSpec]) -> None:
    validate_scene(cones, args.plane_half_extent)
    if args.surface_samples < 20:
        raise ValueError("--surface-samples must be at least 20.")
    if args.frustum_radial_samples < 24:
        raise ValueError("--frustum-radial-samples must be at least 24.")
    if args.frustum_angular_samples < 32:
        raise ValueError("--frustum-angular-samples must be at least 32.")
    if args.traversability_threshold < 0:
        raise ValueError("--traversability-threshold must be greater than or equal to 0.")
    if args.make_xytheta:
        if args.xytheta_grid_size < 8:
            raise ValueError("--xytheta-grid-size must be at least 8.")
        if args.xytheta_theta_samples < 8:
            raise ValueError("--xytheta-theta-samples must be at least 8.")
        if not 0.0 < args.xytheta_alpha <= 1.0:
            raise ValueError("--xytheta-alpha must be in the range (0, 1].")
        if not 0.0 < args.xytheta_untraversable_alpha <= 1.0:
            raise ValueError("--xytheta-untraversable-alpha must be in the range (0, 1].")
        if args.xytheta_path_width <= 0:
            raise ValueError("--xytheta-path-width must be greater than 0.")
        if not 0.0 <= args.xytheta_heading_tolerance <= 180.0:
            raise ValueError("--xytheta-heading-tolerance must be between 0 and 180 degrees.")


def main() -> None:
    args = parse_args()
    cones = build_cones_from_args(args)
    validate_args(args, cones)

    left, right = cones
    path_start = tuple(args.xytheta_path_start) if args.xytheta_path_start is not None else (
        left.center[0],
        left.center[1],
        0.0,
    )
    path_goal = tuple(args.xytheta_path_goal) if args.xytheta_path_goal is not None else (
        right.center[0],
        right.center[1],
        0.0,
    )

    draw_scene_terrain(
        args.output,
        cones,
        args.plane_half_extent,
        args.surface_samples,
        args.frustum_radial_samples,
        args.frustum_angular_samples,
        args.surface_color,
        args.edge_color,
        args.edge_width,
        args.elevation,
        args.azimuth,
        args.show,
    )
    print(f"Saved X-Y-Z terrain image: {args.output}")
    print(
        "Scene: "
        f"left_center={left.center}, right_center={right.center}, "
        f"plane_half_extent={args.plane_half_extent}"
    )

    if args.make_xytheta:
        path_array = draw_xytheta_traversability_volume(
            args.xytheta_output,
            cones,
            args.plane_half_extent,
            args.traversability_threshold,
            args.xytheta_grid_size,
            args.xytheta_theta_samples,
            args.xytheta_color,
            args.xytheta_alpha,
            args.xytheta_untraversable_color,
            args.xytheta_untraversable_alpha,
            not args.no_xytheta_path,
            path_start,
            path_goal,
            args.xytheta_path_color,
            args.xytheta_path_width,
            args.xytheta_heading_tolerance,
            args.xytheta_elevation,
            args.xytheta_azimuth,
            args.show,
        )
        print(f"Saved X-Y-Theta traversability volume: {args.xytheta_output}")

        if not args.no_sync_xyz:
            draw_scene_terrain(
                args.xyz_output,
                cones,
                args.plane_half_extent,
                args.surface_samples,
                args.frustum_radial_samples,
                args.frustum_angular_samples,
                args.surface_color,
                args.edge_color,
                args.edge_width,
                args.xyz_elevation,
                args.xyz_azimuth,
                args.show,
                path_array,
                args.xytheta_path_color,
                args.xytheta_path_width,
                "Synchronized Traversable Path on Two-Frustum X-Y-Z Terrain",
            )
            print(f"Saved synchronized X-Y-Z path image: {args.xyz_output}")

    if args.show:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
