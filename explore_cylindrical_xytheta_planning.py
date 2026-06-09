#!/usr/bin/env python3
"""Exploration-style planning demo with cylindrical X/Y-as-radius views.

The full terrain is used only as a simulation oracle for revealing local sensor
observations. The planner still searches in the original X-Y-Theta state space,
while this copy also renders cylindrical views where theta is the angular
coordinate and either X or Y is visualized as the radius.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

import generate_two_frustum_traversability as terrain


DEFAULT_START = (-4.5, 0.0, 0.0)
DEFAULT_GOAL = (4.5, 0.0, 0.0)
DEFAULT_SENSOR_RADIUS = 2.3
DEFAULT_EXECUTE_SPATIAL_STEPS = 7
DEFAULT_MAX_ITERATIONS = 40
DEFAULT_FRONTIER_CANDIDATES = 60
DEFAULT_FRONTIER_GOAL_WEIGHT = 1.0
DEFAULT_XYZ_OUTPUT = "cylindrical_exploration_xyz_path.png"
DEFAULT_MAP_OUTPUT = "cylindrical_exploration_known_map.png"
DEFAULT_ANIMATION_OUTPUT = "cylindrical_exploration_walk.gif"
DEFAULT_XYTHETA_ANIMATION_OUTPUT = "cylindrical_exploration_xytheta_walk.gif"
DEFAULT_CYLINDRICAL_X_OUTPUT = "cylindrical_x_as_r_exploration.png"
DEFAULT_CYLINDRICAL_Y_OUTPUT = "cylindrical_y_as_r_exploration.png"
DEFAULT_CYLINDRICAL_X_ANIMATION_OUTPUT = "cylindrical_x_as_r_walk.gif"
DEFAULT_CYLINDRICAL_Y_ANIMATION_OUTPUT = "cylindrical_y_as_r_walk.gif"
DEFAULT_ANIMATION_STRIDE = 5
DEFAULT_ANIMATION_INTERVAL_MS = 90
DEFAULT_ANIMATION_MAX_FRAMES = 220
DEFAULT_XYTHETA_ANIMATION_THETA_STRIDE = 10
DEFAULT_CYLINDRICAL_ANIMATION_THETA_STRIDE = 10
DEFAULT_CYLINDRICAL_BASE_RADIUS = 100.0


@dataclass
class ExplorationFrame:
    pose: np.ndarray
    known_xy: np.ndarray
    frontier_xy: np.ndarray
    path_index: int
    active_goal_xy: tuple[float, float]
    mode: str
    iteration: int


@dataclass
class ExplorationResult:
    path: np.ndarray
    known_xy: np.ndarray
    frontier_xy: np.ndarray
    frames: list[ExplorationFrame]
    reached_goal: bool
    iterations: int
    status: str


def centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def reveal_known_cells(
    known_xy: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    pose: np.ndarray,
    sensor_radius: float,
) -> None:
    dx = x_centers[:, None] - pose[0]
    dy = y_centers[None, :] - pose[1]
    known_xy |= dx * dx + dy * dy <= sensor_radius * sensor_radius


def reveal_path(
    known_xy: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    path: np.ndarray,
    sensor_radius: float,
) -> None:
    for pose in path:
        reveal_known_cells(known_xy, x_centers, y_centers, pose, sensor_radius)


def append_segment(path: np.ndarray, segment: np.ndarray) -> np.ndarray:
    if len(path) == 0:
        return segment.copy()
    if len(segment) <= 1:
        return path
    return np.vstack((path, segment[1:]))


def record_frame(
    frames: list[ExplorationFrame],
    pose: np.ndarray,
    known_xy: np.ndarray,
    traversable_xy: np.ndarray,
    path_index: int,
    active_goal_xy: tuple[float, float],
    mode: str,
    iteration: int,
) -> None:
    frames.append(
        ExplorationFrame(
            pose=pose.copy(),
            known_xy=known_xy.copy(),
            frontier_xy=compute_frontier_mask(known_xy, traversable_xy),
            path_index=path_index,
            active_goal_xy=active_goal_xy,
            mode=mode,
            iteration=iteration,
        )
    )


def execute_segment(
    path: np.ndarray,
    segment: np.ndarray,
    known_xy: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    traversable_xy: np.ndarray,
    sensor_radius: float,
    frames: list[ExplorationFrame],
    active_goal_xy: tuple[float, float],
    mode: str,
    iteration: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(segment) <= 1:
        return path, path[-1].copy()
    for pose in segment[1:]:
        path = np.vstack((path, pose[None, :]))
        reveal_known_cells(known_xy, x_centers, y_centers, pose, sensor_radius)
        record_frame(
            frames,
            pose,
            known_xy,
            traversable_xy,
            len(path) - 1,
            active_goal_xy,
            mode,
            iteration,
        )
    return path, path[-1].copy()


def prefix_by_spatial_steps(path: np.ndarray, spatial_steps: int) -> np.ndarray:
    if len(path) <= 1 or spatial_steps <= 0:
        return path
    executed = 0
    end_index = 1
    for index in range(1, len(path)):
        dx = path[index, 0] - path[index - 1, 0]
        dy = path[index, 1] - path[index - 1, 1]
        if math.hypot(dx, dy) > 1e-10:
            executed += 1
        end_index = index + 1
        if executed >= spatial_steps:
            break
    return path[:end_index]


def shifted_or(mask: np.ndarray, di: int, dj: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    src_i0 = max(0, -di)
    src_i1 = min(mask.shape[0], mask.shape[0] - di)
    src_j0 = max(0, -dj)
    src_j1 = min(mask.shape[1], mask.shape[1] - dj)
    dst_i0 = src_i0 + di
    dst_i1 = src_i1 + di
    dst_j0 = src_j0 + dj
    dst_j1 = src_j1 + dj
    out[dst_i0:dst_i1, dst_j0:dst_j1] = mask[src_i0:src_i1, src_j0:src_j1]
    return out


def compute_frontier_mask(known_xy: np.ndarray, traversable_xy: np.ndarray) -> np.ndarray:
    unknown_xy = ~known_xy
    adjacent_unknown = np.zeros_like(known_xy, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            adjacent_unknown |= shifted_or(unknown_xy, di, dj)
    return known_xy & traversable_xy & adjacent_unknown


def sorted_frontier_points(
    frontier_xy: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    current_pose: np.ndarray,
    goal_xy: tuple[float, float],
    limit: int,
    goal_weight: float,
) -> list[tuple[float, float]]:
    indices = np.argwhere(frontier_xy)
    if len(indices) == 0:
        return []
    fx = x_centers[indices[:, 0]]
    fy = y_centers[indices[:, 1]]
    current_dist = np.hypot(fx - current_pose[0], fy - current_pose[1])
    goal_dist = np.hypot(fx - goal_xy[0], fy - goal_xy[1])
    score = current_dist + goal_weight * goal_dist
    order = np.argsort(score)
    return [(float(fx[i]), float(fy[i])) for i in order[:limit]]


def in_goal_cell(
    pose: np.ndarray,
    goal_xy: tuple[float, float],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
) -> bool:
    ix = terrain.coordinate_to_cell_index(x_edges, float(pose[0]))
    iy = terrain.coordinate_to_cell_index(y_edges, float(pose[1]))
    if ix is None or iy is None:
        return False
    gx = terrain.nearest_center_index(x_centers, goal_xy[0])
    gy = terrain.nearest_center_index(y_centers, goal_xy[1])
    return ix == gx and iy == gy


def find_known_path(
    known_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    start_pose: tuple[float, float, float],
    goal_xy: tuple[float, float],
    plane_half_extent: float,
) -> np.ndarray:
    return terrain.find_path_array(
        known_traversable,
        x_edges,
        y_edges,
        theta_edges,
        start_pose,
        goal_xy,
        plane_half_extent,
        terrain.DEFAULT_XYTHETA_HEADING_TOLERANCE,
        match_goal_theta=False,
    )


def run_exploration(
    cones: tuple[terrain.ConeSpec, terrain.ConeSpec],
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    sensor_radius: float,
    execute_spatial_steps: int,
    max_iterations: int,
    frontier_candidates: int,
    frontier_goal_weight: float,
) -> tuple[ExplorationResult, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    full_traversable, _, x_edges, y_edges, theta_edges = terrain.make_xytheta_state(
        cones,
        plane_half_extent,
        threshold,
        grid_size,
        theta_samples,
    )
    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    known_xy = np.zeros((grid_size, grid_size), dtype=bool)
    traversable_xy = np.any(full_traversable, axis=2)

    goal_xy = (float(goal[0]), float(goal[1]))
    current_pose = np.array(start, dtype=float)
    path = np.array([current_pose], dtype=float)
    frames: list[ExplorationFrame] = []
    reveal_known_cells(known_xy, x_centers, y_centers, current_pose, sensor_radius)

    frontier_xy = compute_frontier_mask(known_xy, traversable_xy)
    record_frame(frames, current_pose, known_xy, traversable_xy, 0, goal_xy, "start", 0)
    status = "max iterations reached"
    reached_goal = False
    iterations_done = 0

    for iteration in range(max_iterations):
        iterations_done = iteration + 1
        known_traversable = full_traversable & known_xy[:, :, None]

        try:
            goal_path = find_known_path(
                known_traversable,
                x_edges,
                y_edges,
                theta_edges,
                tuple(current_pose),
                goal_xy,
                plane_half_extent,
            )
            path, current_pose = execute_segment(
                path,
                goal_path,
                known_xy,
                x_centers,
                y_centers,
                traversable_xy,
                sensor_radius,
                frames,
                goal_xy,
                "goal",
                iterations_done,
            )
            reached_goal = True
            status = "goal reached"
            break
        except ValueError:
            pass

        frontier_xy = compute_frontier_mask(known_xy, traversable_xy)
        candidates = sorted_frontier_points(
            frontier_xy,
            x_centers,
            y_centers,
            current_pose,
            goal_xy,
            frontier_candidates,
            frontier_goal_weight,
        )
        if not candidates:
            status = "no frontier remains"
            break

        selected_path = None
        for frontier_goal in candidates:
            try:
                selected_path = find_known_path(
                    known_traversable,
                    x_edges,
                    y_edges,
                    theta_edges,
                    tuple(current_pose),
                    frontier_goal,
                    plane_half_extent,
                )
                break
            except ValueError:
                continue

        if selected_path is None:
            status = "no reachable frontier"
            break

        segment = prefix_by_spatial_steps(selected_path, execute_spatial_steps)
        if len(segment) <= 1:
            status = "frontier path made no progress"
            break
        path, current_pose = execute_segment(
            path,
            segment,
            known_xy,
            x_centers,
            y_centers,
            traversable_xy,
            sensor_radius,
            frames,
            frontier_goal,
            "frontier",
            iterations_done,
        )
        if in_goal_cell(current_pose, goal_xy, x_edges, y_edges, x_centers, y_centers):
            reached_goal = True
            status = "goal cell reached"
            break

    frontier_xy = compute_frontier_mask(known_xy, traversable_xy)
    result = ExplorationResult(
        path=path,
        known_xy=known_xy,
        frontier_xy=frontier_xy,
        frames=frames,
        reached_goal=reached_goal,
        iterations=iterations_done,
        status=status,
    )
    return result, (full_traversable, x_edges, y_edges, theta_edges, traversable_xy)


def draw_known_map(
    output: Path,
    result: ExplorationResult,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    traversable_xy: np.ndarray,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    state = np.zeros_like(result.known_xy, dtype=int)
    state[result.known_xy & traversable_xy] = 1
    state[result.known_xy & ~traversable_xy] = 2
    state[result.frontier_xy] = 3
    cmap = ListedColormap(["#d8d8d8", "#a7dba0", "#ef8a8a", "#f5d45c"])

    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=150)
    ax.pcolormesh(x_edges, y_edges, state.T, cmap=cmap, shading="flat")
    ax.plot(result.path[:, 0], result.path[:, 1], color="#1f5fbf", linewidth=2.2)
    ax.scatter([start[0]], [start[1]], color="#0b2f6b", s=46, label="start", zorder=5)
    ax.scatter([goal[0]], [goal[1]], color="#111111", marker="*", s=90, label="goal xy", zorder=5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Exploration Map ({result.status}, iterations={result.iterations})")
    ax.legend(loc="upper right")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def sample_frame_indices(total_frames: int, stride: int, max_frames: int) -> list[int]:
    if total_frames <= 0:
        return []
    stride = max(1, stride)
    indices = list(range(0, total_frames, stride))
    if indices[-1] != total_frames - 1:
        indices.append(total_frames - 1)
    if max_frames > 0 and len(indices) > max_frames:
        sampled = np.linspace(0, len(indices) - 1, max_frames, dtype=int)
        indices = [indices[i] for i in sampled]
        if indices[-1] != total_frames - 1:
            indices[-1] = total_frames - 1
    return indices


def path_with_theta_breaks(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(path) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    path = np.asarray(path, dtype=float)
    break_indices = np.flatnonzero(np.abs(np.diff(path[:, 2])) > 180.0) + 1
    if len(break_indices) == 0:
        return path[:, 0], path[:, 1], path[:, 2]

    parts = []
    start = 0
    nan_row = np.array([[np.nan, np.nan, np.nan]], dtype=float)
    for stop in break_indices:
        parts.append(path[start:stop])
        parts.append(nan_row)
        start = stop
    parts.append(path[start:])
    broken_path = np.vstack(parts)
    return broken_path[:, 0], broken_path[:, 1], broken_path[:, 2]


def xytheta_known_points(
    frame: ExplorationFrame,
    full_traversable: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
    theta_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    known_volume = full_traversable[:, :, theta_indices] & frame.known_xy[:, :, None]
    ix, iy, it = np.nonzero(known_volume)
    return x_centers[ix], y_centers[iy], theta_centers[theta_indices[it]]


def xytheta_column_points(
    xy_mask: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
    theta_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ix, iy = np.nonzero(xy_mask)
    if len(ix) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty
    count = len(theta_indices)
    return (
        np.repeat(x_centers[ix], count),
        np.repeat(y_centers[iy], count),
        np.tile(theta_centers[theta_indices], len(ix)),
    )


def cylindrical_radius_offset(base_radius: float) -> float:
    return float(base_radius)


def cylindrical_radius_limit(radius_edges: np.ndarray, base_radius: float) -> float:
    offset = cylindrical_radius_offset(base_radius)
    return max(abs(float(radius_edges[0]) + offset), abs(float(radius_edges[-1]) + offset))


def cylindrical_labels(radius_axis: str) -> tuple[str, str]:
    if radius_axis == "x":
        return "r = R0 + x", "Y"
    if radius_axis == "y":
        return "r = R0 + y", "X"
    raise ValueError("radius_axis must be 'x' or 'y'.")


def cylindrical_embed(
    x_values: np.ndarray,
    y_values: np.ndarray,
    theta_values: np.ndarray,
    radius_axis: str,
    radius_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if radius_axis == "x":
        radius = x_values + radius_offset
        height = y_values
    elif radius_axis == "y":
        radius = y_values + radius_offset
        height = x_values
    else:
        raise ValueError("radius_axis must be 'x' or 'y'.")

    theta_rad = np.deg2rad(theta_values)
    return radius * np.cos(theta_rad), radius * np.sin(theta_rad), height


def cylindrical_path_points(
    path: np.ndarray,
    radius_axis: str,
    radius_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(path) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty
    return cylindrical_embed(path[:, 0], path[:, 1], path[:, 2], radius_axis, radius_offset)


def cylindrical_known_points(
    frame: ExplorationFrame,
    full_traversable: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
    theta_indices: np.ndarray,
    radius_axis: str,
    radius_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    known_volume = full_traversable[:, :, theta_indices] & frame.known_xy[:, :, None]
    ix, iy, it = np.nonzero(known_volume)
    theta_values = theta_centers[theta_indices[it]]
    return cylindrical_embed(
        x_centers[ix],
        y_centers[iy],
        theta_values,
        radius_axis,
        radius_offset,
    )


def cylindrical_column_points(
    xy_mask: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
    theta_indices: np.ndarray,
    radius_axis: str,
    radius_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ix, iy = np.nonzero(xy_mask)
    if len(ix) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty
    count = len(theta_indices)
    x_values = np.repeat(x_centers[ix], count)
    y_values = np.repeat(y_centers[iy], count)
    theta_values = np.tile(theta_centers[theta_indices], len(ix))
    return cylindrical_embed(x_values, y_values, theta_values, radius_axis, radius_offset)


def cylindrical_xy_ring(
    xy: tuple[float, float],
    theta_values: np.ndarray,
    radius_axis: str,
    radius_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = np.full_like(theta_values, float(xy[0]), dtype=float)
    y_values = np.full_like(theta_values, float(xy[1]), dtype=float)
    return cylindrical_embed(x_values, y_values, theta_values, radius_axis, radius_offset)


def draw_exploration_animation(
    output: Path,
    result: ExplorationResult,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    traversable_xy: np.ndarray,
    cones: tuple[terrain.ConeSpec, terrain.ConeSpec],
    plane_half_extent: float,
    sensor_radius: float,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    stride: int,
    interval_ms: int,
    max_frames: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle

    frame_indices = sample_frame_indices(len(result.frames), stride, max_frames)
    if not frame_indices:
        raise ValueError("No exploration frames are available for animation.")

    axis = np.linspace(-plane_half_extent, plane_half_extent, 72)
    x_grid, y_grid = np.meshgrid(axis, axis, indexing="ij")
    z_grid = terrain.scene_height(x_grid, y_grid, cones)
    max_height = max(cone.height for cone in cones)

    cmap = ListedColormap(["#d8d8d8", "#a7dba0", "#ef8a8a", "#f5d45c"])
    fig = plt.figure(figsize=(13.2, 6.2), dpi=120)
    map_ax = fig.add_subplot(1, 2, 1)
    xyz_ax = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)

    initial_frame = result.frames[frame_indices[0]]
    state = frame_state(initial_frame, traversable_xy)
    map_image = map_ax.imshow(
        state.T,
        origin="lower",
        extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=3,
    )
    (map_path_line,) = map_ax.plot([], [], color="#1f5fbf", linewidth=2.0)
    (map_goal_line,) = map_ax.plot([], [], color="#111111", linestyle="--", linewidth=1.1)
    map_robot = map_ax.scatter([], [], color="#f28e2b", s=64, zorder=5)
    map_ax.scatter([start[0]], [start[1]], color="#0b2f6b", s=42, label="start", zorder=5)
    map_ax.scatter([goal[0]], [goal[1]], color="#111111", marker="*", s=92, label="goal xy", zorder=5)
    sensor_circle = Circle((initial_frame.pose[0], initial_frame.pose[1]), sensor_radius, fill=False, color="#2f6fdd", linewidth=1.2)
    map_ax.add_patch(sensor_circle)
    map_ax.set_xlim(x_edges[0], x_edges[-1])
    map_ax.set_ylim(y_edges[0], y_edges[-1])
    map_ax.set_aspect("equal", adjustable="box")
    map_ax.set_xlabel("X")
    map_ax.set_ylabel("Y")
    map_ax.legend(loc="upper right")

    xyz_ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        color=terrain.DEFAULT_SURFACE_COLOR,
        edgecolor=terrain.DEFAULT_EDGE_COLOR,
        linewidth=terrain.DEFAULT_EDGE_WIDTH * 0.25,
        antialiased=True,
        alpha=0.82,
        rstride=1,
        cstride=1,
        zorder=1,
    )
    (xyz_path_line,) = xyz_ax.plot([], [], [], color="#1f5fbf", linewidth=2.2, zorder=10)
    (xyz_robot_line,) = xyz_ax.plot([], [], [], color="#f28e2b", marker="o", markersize=7.0, zorder=11)
    xyz_ax.scatter([start[0]], [start[1]], terrain.scene_height(np.array([start[0]]), np.array([start[1]]), cones), color="#0b2f6b", s=36)
    xyz_ax.scatter([goal[0]], [goal[1]], terrain.scene_height(np.array([goal[0]]), np.array([goal[1]]), cones), color="#111111", marker="*", s=70)
    xyz_ax.set_xlim(-plane_half_extent, plane_half_extent)
    xyz_ax.set_ylim(-plane_half_extent, plane_half_extent)
    xyz_ax.set_zlim(0.0, max_height * 1.18)
    xyz_ax.set_xlabel("X")
    xyz_ax.set_ylabel("Y")
    xyz_ax.set_zlabel("Z")
    xyz_ax.set_box_aspect((1.0, 1.0, max_height / (2.0 * plane_half_extent)))
    xyz_ax.view_init(elev=26.0, azim=-52.0)

    def update(frame_number: int):
        frame = result.frames[frame_indices[frame_number]]
        path_so_far = result.path[: frame.path_index + 1]
        path_z = terrain.scene_height(path_so_far[:, 0], path_so_far[:, 1], cones)
        robot_z = terrain.scene_height(np.array([frame.pose[0]]), np.array([frame.pose[1]]), cones)

        map_image.set_data(frame_state(frame, traversable_xy).T)
        map_path_line.set_data(path_so_far[:, 0], path_so_far[:, 1])
        map_goal_line.set_data([frame.pose[0], frame.active_goal_xy[0]], [frame.pose[1], frame.active_goal_xy[1]])
        map_robot.set_offsets([[frame.pose[0], frame.pose[1]]])
        sensor_circle.center = (frame.pose[0], frame.pose[1])
        map_ax.set_title(
            f"Known map | frame {frame_number + 1}/{len(frame_indices)} | "
            f"mode={frame.mode} | iter={frame.iteration}"
        )

        xyz_path_line.set_data(path_so_far[:, 0], path_so_far[:, 1])
        xyz_path_line.set_3d_properties(path_z)
        xyz_robot_line.set_data([frame.pose[0]], [frame.pose[1]])
        xyz_robot_line.set_3d_properties(robot_z + 0.04)
        xyz_ax.set_title(f"XYZ path | theta={frame.pose[2]:.1f} deg")
        return map_image, map_path_line, map_goal_line, map_robot, sensor_circle, xyz_path_line, xyz_robot_line

    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval_ms, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=max(1, round(1000 / max(1, interval_ms)))))
    plt.close(fig)


def draw_xytheta_exploration_animation(
    output: Path,
    result: ExplorationResult,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    plane_half_extent: float,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    stride: int,
    interval_ms: int,
    max_frames: int,
    theta_stride: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    frame_indices = sample_frame_indices(len(result.frames), stride, max_frames)
    if not frame_indices:
        raise ValueError("No exploration frames are available for animation.")

    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    theta_centers = centers(theta_edges)
    theta_indices = np.arange(0, len(theta_centers), max(1, theta_stride), dtype=int)
    if theta_indices[-1] != len(theta_centers) - 1:
        theta_indices = np.append(theta_indices, len(theta_centers) - 1)

    initial_frame = result.frames[frame_indices[0]]
    known_x, known_y, known_theta = xytheta_known_points(
        initial_frame,
        full_traversable,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
    )
    frontier_x, frontier_y, frontier_theta = xytheta_column_points(
        initial_frame.frontier_xy,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
    )

    fig = plt.figure(figsize=(8.8, 7.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    known_scatter = ax.scatter(
        known_x,
        known_y,
        known_theta,
        color="#73b77a",
        s=4,
        alpha=0.18,
        depthshade=False,
        label="known traversable",
        zorder=2,
    )
    frontier_scatter = ax.scatter(
        frontier_x,
        frontier_y,
        frontier_theta,
        color="#f1c232",
        s=5,
        alpha=0.38,
        depthshade=False,
        label="frontier",
        zorder=3,
    )
    (path_line,) = ax.plot([], [], [], color="#1f5fbf", linewidth=2.2, solid_capstyle="round", zorder=8)
    (robot_line,) = ax.plot([], [], [], color="#f28e2b", marker="o", markersize=7.5, zorder=10)
    (active_goal_line,) = ax.plot(
        [initial_frame.active_goal_xy[0], initial_frame.active_goal_xy[0]],
        [initial_frame.active_goal_xy[1], initial_frame.active_goal_xy[1]],
        [0.0, 360.0],
        color="#f28e2b",
        linestyle="--",
        linewidth=1.4,
        zorder=7,
    )
    ax.plot(
        [goal[0], goal[0]],
        [goal[1], goal[1]],
        [0.0, 360.0],
        color="#111111",
        linewidth=1.8,
        label="goal xy line",
        zorder=6,
    )
    ax.scatter([start[0]], [start[1]], [start[2] % 360.0], color="#0b2f6b", s=44, label="start", zorder=9)

    ax.set_xlim(-plane_half_extent, plane_half_extent)
    ax.set_ylim(-plane_half_extent, plane_half_extent)
    ax.set_zlim(0.0, 360.0)
    ax.set_zticks([0, 90, 180, 270, 360])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Theta (deg)")
    ax.set_box_aspect((1.0, 1.0, 1.18))
    ax.view_init(elev=24.0, azim=-58.0)
    ax.legend(loc="upper left")

    def update(frame_number: int):
        frame = result.frames[frame_indices[frame_number]]
        path_so_far = result.path[: frame.path_index + 1]
        path_x, path_y, path_theta = path_with_theta_breaks(path_so_far)
        known_x, known_y, known_theta = xytheta_known_points(
            frame,
            full_traversable,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
        )
        frontier_x, frontier_y, frontier_theta = xytheta_column_points(
            frame.frontier_xy,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
        )

        known_scatter._offsets3d = (known_x, known_y, known_theta)
        frontier_scatter._offsets3d = (frontier_x, frontier_y, frontier_theta)
        path_line.set_data(path_x, path_y)
        path_line.set_3d_properties(path_theta)
        robot_line.set_data([frame.pose[0]], [frame.pose[1]])
        robot_line.set_3d_properties([frame.pose[2] % 360.0])
        active_goal_line.set_data(
            [frame.active_goal_xy[0], frame.active_goal_xy[0]],
            [frame.active_goal_xy[1], frame.active_goal_xy[1]],
        )
        active_goal_line.set_3d_properties([0.0, 360.0])
        ax.set_title(
            f"X-Y-Theta exploration | frame {frame_number + 1}/{len(frame_indices)} | "
            f"mode={frame.mode} | iter={frame.iteration}"
        )
        return known_scatter, frontier_scatter, path_line, robot_line, active_goal_line

    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval_ms, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=max(1, round(1000 / max(1, interval_ms)))))
    plt.close(fig)


def configure_cylindrical_axes(
    ax,
    radius_axis: str,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    radius_limit: float,
) -> None:
    _, height_label = cylindrical_labels(radius_axis)
    height_edges = y_edges if radius_axis == "x" else x_edges
    ax.set_xlim(-radius_limit, radius_limit)
    ax.set_ylim(-radius_limit, radius_limit)
    ax.set_zlim(float(height_edges[0]), float(height_edges[-1]))
    ax.set_xlabel("r cos(theta)")
    ax.set_ylabel("r sin(theta)")
    ax.set_zlabel(height_label)
    ax.set_box_aspect((1.0, 1.0, 0.82))
    ax.view_init(elev=26.0, azim=-50.0)


def draw_cylindrical_exploration_snapshot(
    output: Path,
    result: ExplorationResult,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    radius_axis: str,
    base_radius: float,
    theta_stride: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    theta_centers = centers(theta_edges)
    theta_indices = np.arange(0, len(theta_centers), max(1, theta_stride), dtype=int)
    if theta_indices[-1] != len(theta_centers) - 1:
        theta_indices = np.append(theta_indices, len(theta_centers) - 1)

    radius_edges = x_edges if radius_axis == "x" else y_edges
    radius_offset = cylindrical_radius_offset(base_radius)
    radius_limit = cylindrical_radius_limit(radius_edges, base_radius)
    radius_label, _ = cylindrical_labels(radius_axis)
    frame = result.frames[-1]

    known_x, known_y, known_z = cylindrical_known_points(
        frame,
        full_traversable,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
        radius_axis,
        radius_offset,
    )
    frontier_x, frontier_y, frontier_z = cylindrical_column_points(
        frame.frontier_xy,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
        radius_axis,
        radius_offset,
    )
    path_x, path_y, path_z = cylindrical_path_points(result.path, radius_axis, radius_offset)
    robot_x, robot_y, robot_z = cylindrical_path_points(frame.pose[None, :], radius_axis, radius_offset)
    start_x, start_y, start_z = cylindrical_path_points(np.array([start], dtype=float), radius_axis, radius_offset)

    ring_theta = np.linspace(0.0, 360.0, 145)
    goal_x, goal_y, goal_z = cylindrical_xy_ring((goal[0], goal[1]), ring_theta, radius_axis, radius_offset)
    active_x, active_y, active_z = cylindrical_xy_ring(
        frame.active_goal_xy,
        ring_theta,
        radius_axis,
        radius_offset,
    )

    fig = plt.figure(figsize=(8.8, 7.4), dpi=150)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.scatter(known_x, known_y, known_z, color="#73b77a", s=4, alpha=0.16, depthshade=False, label="known traversable")
    ax.scatter(frontier_x, frontier_y, frontier_z, color="#f1c232", s=5, alpha=0.38, depthshade=False, label="frontier")
    ax.plot(path_x, path_y, path_z, color="#1f5fbf", linewidth=2.2, solid_capstyle="round", label="executed path")
    ax.plot(active_x, active_y, active_z, color="#f28e2b", linestyle="--", linewidth=1.4, label="active target ring")
    ax.plot(goal_x, goal_y, goal_z, color="#111111", linewidth=1.8, label="goal xy ring")
    ax.scatter(robot_x, robot_y, robot_z, color="#f28e2b", s=54, depthshade=False, label="current state")
    ax.scatter(start_x, start_y, start_z, color="#0b2f6b", s=44, depthshade=False, label="start")
    configure_cylindrical_axes(ax, radius_axis, x_edges, y_edges, radius_limit)
    ax.set_title(f"Cylindrical exploration view ({radius_label}, R0={base_radius:g})")
    ax.legend(loc="upper left")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def draw_cylindrical_exploration_animation(
    output: Path,
    result: ExplorationResult,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    radius_axis: str,
    base_radius: float,
    stride: int,
    interval_ms: int,
    max_frames: int,
    theta_stride: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    frame_indices = sample_frame_indices(len(result.frames), stride, max_frames)
    if not frame_indices:
        raise ValueError("No exploration frames are available for animation.")

    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    theta_centers = centers(theta_edges)
    theta_indices = np.arange(0, len(theta_centers), max(1, theta_stride), dtype=int)
    if theta_indices[-1] != len(theta_centers) - 1:
        theta_indices = np.append(theta_indices, len(theta_centers) - 1)

    radius_edges = x_edges if radius_axis == "x" else y_edges
    radius_offset = cylindrical_radius_offset(base_radius)
    radius_limit = cylindrical_radius_limit(radius_edges, base_radius)
    radius_label, _ = cylindrical_labels(radius_axis)
    ring_theta = np.linspace(0.0, 360.0, 145)
    initial_frame = result.frames[frame_indices[0]]

    known_x, known_y, known_z = cylindrical_known_points(
        initial_frame,
        full_traversable,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
        radius_axis,
        radius_offset,
    )
    frontier_x, frontier_y, frontier_z = cylindrical_column_points(
        initial_frame.frontier_xy,
        x_centers,
        y_centers,
        theta_centers,
        theta_indices,
        radius_axis,
        radius_offset,
    )
    goal_x, goal_y, goal_z = cylindrical_xy_ring((goal[0], goal[1]), ring_theta, radius_axis, radius_offset)
    active_x, active_y, active_z = cylindrical_xy_ring(
        initial_frame.active_goal_xy,
        ring_theta,
        radius_axis,
        radius_offset,
    )
    start_x, start_y, start_z = cylindrical_path_points(np.array([start], dtype=float), radius_axis, radius_offset)

    fig = plt.figure(figsize=(8.8, 7.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    known_scatter = ax.scatter(
        known_x,
        known_y,
        known_z,
        color="#73b77a",
        s=4,
        alpha=0.16,
        depthshade=False,
        label="known traversable",
        zorder=2,
    )
    frontier_scatter = ax.scatter(
        frontier_x,
        frontier_y,
        frontier_z,
        color="#f1c232",
        s=5,
        alpha=0.38,
        depthshade=False,
        label="frontier",
        zorder=3,
    )
    (path_line,) = ax.plot([], [], [], color="#1f5fbf", linewidth=2.2, solid_capstyle="round", zorder=8)
    (robot_line,) = ax.plot([], [], [], color="#f28e2b", marker="o", markersize=7.5, zorder=10)
    (active_goal_line,) = ax.plot(active_x, active_y, active_z, color="#f28e2b", linestyle="--", linewidth=1.4, zorder=7)
    ax.plot(goal_x, goal_y, goal_z, color="#111111", linewidth=1.8, label="goal xy ring", zorder=6)
    ax.scatter(start_x, start_y, start_z, color="#0b2f6b", s=44, depthshade=False, label="start", zorder=9)
    configure_cylindrical_axes(ax, radius_axis, x_edges, y_edges, radius_limit)
    ax.legend(loc="upper left")

    def update(frame_number: int):
        frame = result.frames[frame_indices[frame_number]]
        path_so_far = result.path[: frame.path_index + 1]
        path_x, path_y, path_z = cylindrical_path_points(path_so_far, radius_axis, radius_offset)
        robot_x, robot_y, robot_z = cylindrical_path_points(frame.pose[None, :], radius_axis, radius_offset)
        known_x, known_y, known_z = cylindrical_known_points(
            frame,
            full_traversable,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
            radius_axis,
            radius_offset,
        )
        frontier_x, frontier_y, frontier_z = cylindrical_column_points(
            frame.frontier_xy,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
            radius_axis,
            radius_offset,
        )
        active_x, active_y, active_z = cylindrical_xy_ring(
            frame.active_goal_xy,
            ring_theta,
            radius_axis,
            radius_offset,
        )

        known_scatter._offsets3d = (known_x, known_y, known_z)
        frontier_scatter._offsets3d = (frontier_x, frontier_y, frontier_z)
        path_line.set_data(path_x, path_y)
        path_line.set_3d_properties(path_z)
        robot_line.set_data(robot_x, robot_y)
        robot_line.set_3d_properties(robot_z)
        active_goal_line.set_data(active_x, active_y)
        active_goal_line.set_3d_properties(active_z)
        ax.set_title(
            f"Cylindrical exploration ({radius_label}) | "
            f"R0={base_radius:g} | frame {frame_number + 1}/{len(frame_indices)} | mode={frame.mode}"
        )
        return known_scatter, frontier_scatter, path_line, robot_line, active_goal_line

    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval_ms, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=max(1, round(1000 / max(1, interval_ms)))))
    plt.close(fig)


def frame_state(frame: ExplorationFrame, traversable_xy: np.ndarray) -> np.ndarray:
    state = np.zeros_like(frame.known_xy, dtype=int)
    state[frame.known_xy & traversable_xy] = 1
    state[frame.known_xy & ~traversable_xy] = 2
    state[frame.frontier_xy] = 3
    return state


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run an exploration-style X-Y-Theta planning demo.")
    parser.add_argument("--goal", type=float, nargs="+", default=DEFAULT_GOAL, metavar="VALUE")
    parser.add_argument("--start", type=float, nargs=3, default=DEFAULT_START, metavar=("X", "Y", "THETA"))
    parser.add_argument("--grid-size", type=int, default=terrain.DEFAULT_XYTHETA_GRID_SIZE)
    parser.add_argument("--theta-samples", type=int, default=terrain.DEFAULT_XYTHETA_THETA_SAMPLES)
    parser.add_argument("--traversability-threshold", type=float, default=terrain.DEFAULT_TRAVERSABILITY_THRESHOLD)
    parser.add_argument("--plane-half-extent", type=float, default=terrain.DEFAULT_PLANE_HALF_EXTENT)
    parser.add_argument("--sensor-radius", type=float, default=DEFAULT_SENSOR_RADIUS)
    parser.add_argument("--execute-spatial-steps", type=int, default=DEFAULT_EXECUTE_SPATIAL_STEPS)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--frontier-candidates", type=int, default=DEFAULT_FRONTIER_CANDIDATES)
    parser.add_argument("--frontier-goal-weight", type=float, default=DEFAULT_FRONTIER_GOAL_WEIGHT)
    parser.add_argument("--xyz-output", type=Path, default=here / DEFAULT_XYZ_OUTPUT)
    parser.add_argument("--map-output", type=Path, default=here / DEFAULT_MAP_OUTPUT)
    parser.add_argument("--cylindrical-x-output", type=Path, default=here / DEFAULT_CYLINDRICAL_X_OUTPUT)
    parser.add_argument("--cylindrical-y-output", type=Path, default=here / DEFAULT_CYLINDRICAL_Y_OUTPUT)
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--animation-output", type=Path, default=here / DEFAULT_ANIMATION_OUTPUT)
    parser.add_argument("--xytheta-animation-output", type=Path, default=here / DEFAULT_XYTHETA_ANIMATION_OUTPUT)
    parser.add_argument(
        "--cylindrical-x-animation-output",
        type=Path,
        default=here / DEFAULT_CYLINDRICAL_X_ANIMATION_OUTPUT,
    )
    parser.add_argument(
        "--cylindrical-y-animation-output",
        type=Path,
        default=here / DEFAULT_CYLINDRICAL_Y_ANIMATION_OUTPUT,
    )
    parser.add_argument("--animation-stride", type=int, default=DEFAULT_ANIMATION_STRIDE)
    parser.add_argument("--animation-interval", type=int, default=DEFAULT_ANIMATION_INTERVAL_MS)
    parser.add_argument("--animation-max-frames", type=int, default=DEFAULT_ANIMATION_MAX_FRAMES)
    parser.add_argument("--xytheta-animation-theta-stride", type=int, default=DEFAULT_XYTHETA_ANIMATION_THETA_STRIDE)
    parser.add_argument("--cylindrical-base-radius", type=float, default=DEFAULT_CYLINDRICAL_BASE_RADIUS)
    parser.add_argument(
        "--cylindrical-animation-theta-stride",
        type=int,
        default=DEFAULT_CYLINDRICAL_ANIMATION_THETA_STRIDE,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.goal) not in (2, 3):
        raise ValueError("--goal expects X Y, or X Y Z. Z is accepted for XYZ goal notation but planning uses X Y.")
    if args.grid_size < 8:
        raise ValueError("--grid-size must be at least 8.")
    if args.theta_samples < 8:
        raise ValueError("--theta-samples must be at least 8.")
    if args.sensor_radius <= 0:
        raise ValueError("--sensor-radius must be greater than 0.")
    if args.execute_spatial_steps <= 0:
        raise ValueError("--execute-spatial-steps must be greater than 0.")
    if args.animation_stride <= 0:
        raise ValueError("--animation-stride must be greater than 0.")
    if args.animation_interval <= 0:
        raise ValueError("--animation-interval must be greater than 0.")
    if args.xytheta_animation_theta_stride <= 0:
        raise ValueError("--xytheta-animation-theta-stride must be greater than 0.")
    if args.cylindrical_base_radius <= args.plane_half_extent:
        raise ValueError("--cylindrical-base-radius must be larger than --plane-half-extent.")
    if args.cylindrical_animation_theta_stride <= 0:
        raise ValueError("--cylindrical-animation-theta-stride must be greater than 0.")

    cones = terrain.default_cones()
    result, arrays = run_exploration(
        cones,
        args.plane_half_extent,
        args.traversability_threshold,
        args.grid_size,
        args.theta_samples,
        tuple(args.start),
        tuple(args.goal),
        args.sensor_radius,
        args.execute_spatial_steps,
        args.max_iterations,
        args.frontier_candidates,
        args.frontier_goal_weight,
    )
    full_traversable, x_edges, y_edges, theta_edges, traversable_xy = arrays
    terrain.draw_scene_terrain(
        args.xyz_output,
        cones,
        args.plane_half_extent,
        terrain.DEFAULT_SURFACE_SAMPLES,
        terrain.DEFAULT_FRUSTUM_RADIAL_SAMPLES,
        terrain.DEFAULT_FRUSTUM_ANGULAR_SAMPLES,
        terrain.DEFAULT_SURFACE_COLOR,
        terrain.DEFAULT_EDGE_COLOR,
        terrain.DEFAULT_EDGE_WIDTH,
        26.0,
        -52.0,
        False,
        result.path,
        "#1f5fbf",
        terrain.DEFAULT_XYTHETA_PATH_WIDTH,
        "Exploration-Style X-Y-Theta Path on X-Y-Z Terrain",
    )
    draw_known_map(args.map_output, result, x_edges, y_edges, traversable_xy, tuple(args.start), tuple(args.goal))
    draw_cylindrical_exploration_snapshot(
        args.cylindrical_x_output,
        result,
        full_traversable,
        x_edges,
        y_edges,
        theta_edges,
        tuple(args.start),
        tuple(args.goal),
        "x",
        args.cylindrical_base_radius,
        args.cylindrical_animation_theta_stride,
    )
    draw_cylindrical_exploration_snapshot(
        args.cylindrical_y_output,
        result,
        full_traversable,
        x_edges,
        y_edges,
        theta_edges,
        tuple(args.start),
        tuple(args.goal),
        "y",
        args.cylindrical_base_radius,
        args.cylindrical_animation_theta_stride,
    )
    if args.animate:
        draw_exploration_animation(
            args.animation_output,
            result,
            x_edges,
            y_edges,
            traversable_xy,
            cones,
            args.plane_half_extent,
            args.sensor_radius,
            tuple(args.start),
            tuple(args.goal),
            args.animation_stride,
            args.animation_interval,
            args.animation_max_frames,
        )
        draw_xytheta_exploration_animation(
            args.xytheta_animation_output,
            result,
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            args.plane_half_extent,
            tuple(args.start),
            tuple(args.goal),
            args.animation_stride,
            args.animation_interval,
            args.animation_max_frames,
            args.xytheta_animation_theta_stride,
        )
        draw_cylindrical_exploration_animation(
            args.cylindrical_x_animation_output,
            result,
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            tuple(args.start),
            tuple(args.goal),
            "x",
            args.cylindrical_base_radius,
            args.animation_stride,
            args.animation_interval,
            args.animation_max_frames,
            args.cylindrical_animation_theta_stride,
        )
        draw_cylindrical_exploration_animation(
            args.cylindrical_y_animation_output,
            result,
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            tuple(args.start),
            tuple(args.goal),
            "y",
            args.cylindrical_base_radius,
            args.animation_stride,
            args.animation_interval,
            args.animation_max_frames,
            args.cylindrical_animation_theta_stride,
        )

    print(f"Exploration status: {result.status}")
    print(f"Reached goal: {result.reached_goal}")
    print(f"Iterations: {result.iterations}")
    print(f"Path points: {len(result.path)}")
    print(f"History frames: {len(result.frames)}")
    print(f"Known cells: {int(np.count_nonzero(result.known_xy))}/{result.known_xy.size}")
    print(f"Saved XYZ path image: {args.xyz_output}")
    print(f"Saved known/frontier map: {args.map_output}")
    print(f"Saved cylindrical X-as-r image: {args.cylindrical_x_output}")
    print(f"Saved cylindrical Y-as-r image: {args.cylindrical_y_output}")
    if args.animate:
        print(f"Saved exploration animation: {args.animation_output}")
        print(f"Saved X-Y-Theta exploration animation: {args.xytheta_animation_output}")
        print(f"Saved cylindrical X-as-r animation: {args.cylindrical_x_animation_output}")
        print(f"Saved cylindrical Y-as-r animation: {args.cylindrical_y_animation_output}")


if __name__ == "__main__":
    main()
