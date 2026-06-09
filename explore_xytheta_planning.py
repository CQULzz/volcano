#!/usr/bin/env python3
"""Exploration-style planning demo in X-Y-Theta space.

The full terrain is used only as a simulation oracle for revealing local sensor
observations. The planner itself sees only the currently known X-Y cells.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import math
from pathlib import Path

import numpy as np

import generate_two_frustum_traversability as terrain


DEFAULT_LEFT_CENTER = (-7.5, 0.0)
DEFAULT_RIGHT_CENTER = (7.5, 0.0)
DEFAULT_START = (DEFAULT_LEFT_CENTER[0], DEFAULT_LEFT_CENTER[1], 0.0)
DEFAULT_GOAL = (DEFAULT_RIGHT_CENTER[0], DEFAULT_RIGHT_CENTER[1], 0.0)
DEFAULT_PLANE_HALF_EXTENT = 14.0
DEFAULT_SENSOR_RADIUS = 2.3
DEFAULT_GOAL_REACH_RADIUS = 1.0
DEFAULT_EXECUTE_SPATIAL_STEPS = 7
DEFAULT_MAX_ITERATIONS = 40
DEFAULT_FRONTIER_CANDIDATES = 60
DEFAULT_FRONTIER_GOAL_WEIGHT = 3.0
DEFAULT_XYZ_OUTPUT = "exploration_xyz_path.png"
DEFAULT_MAP_OUTPUT = "exploration_known_map.png"
DEFAULT_ANIMATION_OUTPUT = "exploration_walk.gif"
DEFAULT_XYTHETA_ANIMATION_OUTPUT = "exploration_xytheta_walk.gif"
DEFAULT_DEBUG_VIDEO_OUTPUT = "vgraph_navigation_debug.gif"
DEFAULT_DEBUG_MP4_OUTPUT = "vgraph_navigation_debug.mp4"
DEFAULT_ANIMATION_STRIDE = 5
DEFAULT_ANIMATION_INTERVAL_MS = 90
DEFAULT_ANIMATION_MAX_FRAMES = 220
DEFAULT_XYTHETA_ANIMATION_THETA_STRIDE = 10
DEFAULT_PLANNER = "vgraph"
DEFAULT_VGRAPH_APPROX_EPSILON = 1.0
DEFAULT_VGRAPH_MIN_NODE_SEPARATION_CELLS = 2
DEFAULT_VGRAPH_MAX_EDGE_LENGTH = 0.0
DEFAULT_VGRAPH_K_NEIGHBORS = 8
DEFAULT_VGRAPH_MAX_GOAL_NODES = 12
DEFAULT_VEHICLE_MIN_TURN_RADIUS = 0.8
DEFAULT_VEHICLE_EDGE_SAMPLE_STEP = 0.18
DEFAULT_VEHICLE_EDGE_MAX_EXPANSIONS = 1200
DEFAULT_VEHICLE_ALLOW_REVERSE = True


@dataclass(frozen=True)
class VGraphNode:
    id: int
    state: tuple[float, float, float]
    kind: str
    cell: tuple[int, int, int]

    @property
    def xy(self) -> tuple[float, float]:
        return self.state[0], self.state[1]

    @property
    def theta(self) -> float:
        return self.state[2]


@dataclass
class VGraphSnapshot:
    nodes: list[VGraphNode]
    edges: list[tuple[int, int]]
    edge_paths: dict[tuple[int, int], np.ndarray]
    route_node_ids: list[int]
    route_path: np.ndarray | None
    selected_node_id: int | None
    rejected_edges: list[tuple[int, int, str]]
    rejected_targets: list[str]
    status: str


@dataclass(frozen=True)
class VGraphCandidate:
    target_node_id: int
    route_node_ids: list[int]
    route_path: np.ndarray
    score: float


@dataclass
class ExplorationFrame:
    pose: np.ndarray
    known_xy: np.ndarray
    frontier_xy: np.ndarray
    path_index: int
    active_goal_xy: tuple[float, float]
    mode: str
    iteration: int
    vgraph: VGraphSnapshot | None = None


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


def default_exploration_cones() -> tuple[terrain.ConeSpec, terrain.ConeSpec]:
    left, right = terrain.default_cones()
    return (
        terrain.ConeSpec(
            DEFAULT_LEFT_CENTER,
            left.base_radius,
            left.top_radius,
            left.height,
            left.base_blend,
            left.top_blend,
        ),
        terrain.ConeSpec(
            DEFAULT_RIGHT_CENTER,
            right.base_radius,
            right.top_radius,
            right.height,
            right.base_blend,
            right.top_blend,
        ),
    )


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
    vgraph_snapshot: VGraphSnapshot | None = None,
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
            vgraph=vgraph_snapshot,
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
    snapshot_builder=None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(segment) <= 1:
        return path, path[-1].copy()
    for pose in segment[1:]:
        path = np.vstack((path, pose[None, :]))
        reveal_known_cells(known_xy, x_centers, y_centers, pose, sensor_radius)
        vgraph_snapshot = snapshot_builder(pose, known_xy) if snapshot_builder is not None else None
        record_frame(
            frames,
            pose,
            known_xy,
            traversable_xy,
            len(path) - 1,
            active_goal_xy,
            mode,
            iteration,
            vgraph_snapshot,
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


def in_goal_region(
    pose: np.ndarray,
    goal_xy: tuple[float, float],
    goal_reach_radius: float,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
) -> bool:
    if math.hypot(float(pose[0]) - goal_xy[0], float(pose[1]) - goal_xy[1]) <= goal_reach_radius:
        return True
    return in_goal_cell(pose, goal_xy, x_edges, y_edges, x_centers, y_centers)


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


def cell_in_bounds(cell: tuple[int, int], shape: tuple[int, int]) -> bool:
    return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]


def state_cell_in_bounds(cell: tuple[int, int, int], shape: tuple[int, int, int]) -> bool:
    return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1] and 0 <= cell[2] < shape[2]


def wrap_angle_degrees(theta: float) -> float:
    return float(theta % 360.0)


def shortest_angle_delta(start: float, end: float) -> float:
    return float((end - start + 180.0) % 360.0 - 180.0)


def mod2pi(angle: float) -> float:
    return float(angle % (2.0 * math.pi))


def bearing_degrees(start_xy: tuple[float, float], end_xy: tuple[float, float]) -> float:
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    if math.hypot(dx, dy) < 1e-9:
        return 0.0
    return wrap_angle_degrees(math.degrees(math.atan2(dy, dx)))


def xy_to_cell(
    xy: tuple[float, float],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> tuple[int, int] | None:
    ix = terrain.coordinate_to_cell_index(x_edges, xy[0])
    iy = terrain.coordinate_to_cell_index(y_edges, xy[1])
    if ix is None or iy is None:
        return None
    return ix, iy


def cell_to_xy(
    cell: tuple[int, int],
    x_centers: np.ndarray,
    y_centers: np.ndarray,
) -> tuple[float, float]:
    return float(x_centers[cell[0]]), float(y_centers[cell[1]])


def state_to_cell(
    state: tuple[float, float, float],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_centers: np.ndarray,
) -> tuple[int, int, int] | None:
    xy_cell = xy_to_cell((state[0], state[1]), x_edges, y_edges)
    if xy_cell is None:
        return None
    theta_index = terrain.nearest_angle_index(theta_centers, state[2])
    return xy_cell[0], xy_cell[1], theta_index


def cell_to_state(
    cell: tuple[int, int, int],
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    theta_centers: np.ndarray,
) -> tuple[float, float, float]:
    return float(x_centers[cell[0]]), float(y_centers[cell[1]]), float(theta_centers[cell[2]])


def nearest_valid_cell(
    cell: tuple[int, int],
    valid_mask: np.ndarray,
    search_radius: int,
) -> tuple[int, int] | None:
    if cell_in_bounds(cell, valid_mask.shape) and valid_mask[cell]:
        return cell

    best_cell = None
    best_dist = math.inf
    for radius in range(1, search_radius + 1):
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                candidate = (cell[0] + di, cell[1] + dj)
                if not cell_in_bounds(candidate, valid_mask.shape) or not valid_mask[candidate]:
                    continue
                dist = di * di + dj * dj
                if dist < best_dist:
                    best_cell = candidate
                    best_dist = dist
        if best_cell is not None:
            return best_cell
    return None


def nearest_traversable_theta_index(
    full_traversable: np.ndarray,
    xy_cell: tuple[int, int],
    theta_centers: np.ndarray,
    target_theta: float,
) -> int | None:
    if not cell_in_bounds(xy_cell, full_traversable.shape[:2]):
        return None
    valid_theta = np.flatnonzero(full_traversable[xy_cell[0], xy_cell[1], :])
    if len(valid_theta) == 0:
        return None
    deltas = np.abs(((theta_centers[valid_theta] - target_theta + 180.0) % 360.0) - 180.0)
    return int(valid_theta[int(np.argmin(deltas))])


def candidate_theta_indices_for_cell(
    full_traversable: np.ndarray,
    xy_cell: tuple[int, int],
    theta_centers: np.ndarray,
    target_thetas: list[float],
    max_count: int,
) -> list[int]:
    result: list[int] = []
    for theta in target_thetas + [0.0, 90.0, 180.0, 270.0]:
        if len(result) >= max_count:
            break
        theta_index = nearest_traversable_theta_index(full_traversable, xy_cell, theta_centers, theta)
        if theta_index is not None and theta_index not in result:
            result.append(theta_index)
    return result


def add_vgraph_node(
    nodes: list[VGraphNode],
    kind: str,
    cell: tuple[int, int, int],
    state: tuple[float, float, float],
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    min_separation_cells: int,
) -> int | None:
    if (
        not state_cell_in_bounds(cell, full_traversable.shape)
        or not known_xy[cell[0], cell[1]]
        or not full_traversable[cell]
    ):
        return None

    min_sep_sq = min_separation_cells * min_separation_cells
    for node in nodes:
        di = node.cell[0] - cell[0]
        dj = node.cell[1] - cell[1]
        dist_sq = di * di + dj * dj
        theta_gap = abs(node.cell[2] - cell[2])
        theta_gap = min(theta_gap, full_traversable.shape[2] - theta_gap)
        if dist_sq == 0 and theta_gap == 0:
            return None
        if kind in ("frontier", "terrain_contour") and node.kind == kind and dist_sq < min_sep_sq and theta_gap <= 1:
            return None

    node_id = len(nodes)
    nodes.append(
        VGraphNode(
            node_id,
            (float(state[0]), float(state[1]), wrap_angle_degrees(state[2])),
            kind,
            cell,
        )
    )
    return node_id


def extract_vgraph_contour_cells(
    contour_mask: np.ndarray,
    valid_mask: np.ndarray,
    approx_epsilon: float,
    min_separation_cells: int,
) -> list[tuple[int, int]]:
    if not np.any(contour_mask):
        return []

    try:
        import cv2
    except ImportError as exc:
        raise ValueError("OpenCV is required for V-graph contour extraction.") from exc

    image = (contour_mask.T.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cells: list[tuple[int, int]] = []
    min_sep_sq = min_separation_cells * min_separation_cells
    search_radius = max(2, min_separation_cells * 2)

    for contour in contours:
        if len(contour) < 3 or cv2.contourArea(contour) < 0.5:
            continue
        approx = cv2.approxPolyDP(contour, approx_epsilon, True)
        for point in approx.reshape(-1, 2):
            raw_cell = (
                int(np.clip(round(float(point[0])), 0, valid_mask.shape[0] - 1)),
                int(np.clip(round(float(point[1])), 0, valid_mask.shape[1] - 1)),
            )
            cell = nearest_valid_cell(raw_cell, valid_mask, search_radius)
            if cell is None:
                continue
            if any((cell[0] - old[0]) ** 2 + (cell[1] - old[1]) ** 2 < min_sep_sq for old in cells):
                continue
            cells.append(cell)
    return cells


def vgraph_state_distance(
    state_a: tuple[float, float, float],
    state_b: tuple[float, float, float],
    x_edges: np.ndarray,
) -> float:
    theta_weight = (x_edges[-1] - x_edges[0]) / 360.0
    dx = state_b[0] - state_a[0]
    dy = state_b[1] - state_a[1]
    dtheta = shortest_angle_delta(state_a[2], state_b[2]) * theta_weight
    return math.sqrt(dx * dx + dy * dy + dtheta * dtheta)


def dubins_lsl(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    tmp = distance + math.sin(alpha) - math.sin(beta)
    p_sq = 2.0 + distance * distance - 2.0 * math.cos(alpha - beta) + 2.0 * distance * (
        math.sin(alpha) - math.sin(beta)
    )
    if p_sq < -1e-9:
        return None
    p = math.sqrt(max(0.0, p_sq))
    angle = math.atan2(math.cos(beta) - math.cos(alpha), tmp)
    return mod2pi(-alpha + angle), p, mod2pi(beta - angle)


def dubins_rsr(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    tmp = distance - math.sin(alpha) + math.sin(beta)
    p_sq = 2.0 + distance * distance - 2.0 * math.cos(alpha - beta) + 2.0 * distance * (
        -math.sin(alpha) + math.sin(beta)
    )
    if p_sq < -1e-9:
        return None
    p = math.sqrt(max(0.0, p_sq))
    angle = math.atan2(math.cos(alpha) - math.cos(beta), tmp)
    return mod2pi(alpha - angle), p, mod2pi(-beta + angle)


def dubins_lsr(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    p_sq = -2.0 + distance * distance + 2.0 * math.cos(alpha - beta) + 2.0 * distance * (
        math.sin(alpha) + math.sin(beta)
    )
    if p_sq < -1e-9:
        return None
    p = math.sqrt(max(0.0, p_sq))
    angle = math.atan2(-math.cos(alpha) - math.cos(beta), distance + math.sin(alpha) + math.sin(beta)) - math.atan2(
        -2.0, p
    )
    return mod2pi(-alpha + angle), p, mod2pi(-beta + angle)


def dubins_rsl(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    p_sq = distance * distance - 2.0 + 2.0 * math.cos(alpha - beta) - 2.0 * distance * (
        math.sin(alpha) + math.sin(beta)
    )
    if p_sq < -1e-9:
        return None
    p = math.sqrt(max(0.0, p_sq))
    angle = math.atan2(math.cos(alpha) + math.cos(beta), distance - math.sin(alpha) - math.sin(beta)) - math.atan2(
        2.0, p
    )
    return mod2pi(alpha - angle), p, mod2pi(beta - angle)


def dubins_rlr(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    tmp = (
        6.0
        - distance * distance
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (math.sin(alpha) - math.sin(beta))
    ) / 8.0
    if abs(tmp) > 1.0 + 1e-9:
        return None
    angle = math.acos(float(np.clip(tmp, -1.0, 1.0)))
    p = mod2pi(2.0 * math.pi - angle)
    t = mod2pi(
        alpha
        - math.atan2(math.cos(alpha) - math.cos(beta), distance - math.sin(alpha) + math.sin(beta))
        + 0.5 * p
    )
    return t, p, mod2pi(alpha - beta - t + p)


def dubins_lrl(alpha: float, beta: float, distance: float) -> tuple[float, float, float] | None:
    tmp = (
        6.0
        - distance * distance
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (-math.sin(alpha) + math.sin(beta))
    ) / 8.0
    if abs(tmp) > 1.0 + 1e-9:
        return None
    angle = math.acos(float(np.clip(tmp, -1.0, 1.0)))
    p = mod2pi(2.0 * math.pi - angle)
    t = mod2pi(
        -alpha
        - math.atan2(math.cos(alpha) - math.cos(beta), distance + math.sin(alpha) - math.sin(beta))
        + 0.5 * p
    )
    return t, p, mod2pi(beta - alpha - t + p)


def shortest_dubins_parameters(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    min_turn_radius: float,
) -> tuple[str, tuple[float, float, float], float] | None:
    dx = (goal[0] - start[0]) / min_turn_radius
    dy = (goal[1] - start[1]) / min_turn_radius
    distance = math.hypot(dx, dy)
    heading = math.atan2(dy, dx)
    alpha = mod2pi(math.radians(start[2]) - heading)
    beta = mod2pi(math.radians(goal[2]) - heading)
    solvers = (
        ("LSL", dubins_lsl),
        ("RSR", dubins_rsr),
        ("LSR", dubins_lsr),
        ("RSL", dubins_rsl),
        ("RLR", dubins_rlr),
        ("LRL", dubins_lrl),
    )
    best: tuple[str, tuple[float, float, float], float] | None = None
    for word, solver in solvers:
        params = solver(alpha, beta, distance)
        if params is None:
            continue
        length = (params[0] + params[1] + params[2]) * min_turn_radius
        if best is None or length < best[2]:
            best = (word, params, length)
    return best


def step_dubins_pose(
    x: float,
    y: float,
    theta: float,
    mode: str,
    normalized_step: float,
    min_turn_radius: float,
) -> tuple[float, float, float]:
    if mode == "S":
        return (
            x + normalized_step * min_turn_radius * math.cos(theta),
            y + normalized_step * min_turn_radius * math.sin(theta),
            theta,
        )

    sign = 1.0 if mode == "L" else -1.0
    next_theta = theta + sign * normalized_step
    return (
        x + sign * min_turn_radius * (math.sin(next_theta) - math.sin(theta)),
        y - sign * min_turn_radius * (math.cos(next_theta) - math.cos(theta)),
        next_theta,
    )


def sample_dubins_path(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    word: str,
    params: tuple[float, float, float],
    min_turn_radius: float,
    sample_step: float,
) -> np.ndarray:
    x = float(start[0])
    y = float(start[1])
    theta = math.radians(float(start[2]))
    points = [(x, y, wrap_angle_degrees(math.degrees(theta)))]
    normalized_step = max(sample_step / min_turn_radius, 1e-6)

    for mode, segment_length in zip(word, params):
        traveled = 0.0
        while traveled < segment_length - 1e-9:
            step = min(normalized_step, segment_length - traveled)
            x, y, theta = step_dubins_pose(x, y, theta, mode, step, min_turn_radius)
            points.append((float(x), float(y), wrap_angle_degrees(math.degrees(theta))))
            traveled += step

    final = (float(goal[0]), float(goal[1]), wrap_angle_degrees(float(goal[2])))
    if math.hypot(points[-1][0] - final[0], points[-1][1] - final[1]) < max(sample_step, 1e-6):
        points[-1] = final
    return np.asarray(points, dtype=float)


def is_vgraph_state_valid(
    state: tuple[float, float, float],
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_centers: np.ndarray,
) -> tuple[bool, str]:
    cell = state_to_cell(state, x_edges, y_edges, theta_centers)
    if cell is None:
        return False, "outside"
    if not known_xy[cell[0], cell[1]]:
        return False, "unknown"
    if not full_traversable[cell]:
        return False, "blocked_xytheta"
    return True, ""


def validate_kinematic_path(
    path: np.ndarray,
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_centers: np.ndarray,
) -> str:
    for state in path:
        valid, reason = is_vgraph_state_valid(tuple(state), full_traversable, known_xy, x_edges, y_edges, theta_centers)
        if not valid:
            return f"kinematic_{reason}"
    return ""


def direct_dubins_edge_path(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_centers: np.ndarray,
    min_turn_radius: float,
    sample_step: float,
    max_edge_length: float,
) -> tuple[np.ndarray | None, str, float]:
    solution = shortest_dubins_parameters(start, goal, min_turn_radius)
    if solution is None:
        return None, "no_dubins_solution", math.inf
    word, params, length = solution
    if max_edge_length > 0.0 and length > max_edge_length:
        return None, "too_long", length
    path = sample_dubins_path(start, goal, word, params, min_turn_radius, sample_step)
    reason = validate_kinematic_path(path, full_traversable, known_xy, x_edges, y_edges, theta_centers)
    if reason:
        return None, reason, length
    return path, "", length


def kinematic_step_state(
    state: tuple[float, float, float],
    curvature: float,
    step_length: float,
) -> tuple[float, float, float]:
    theta = math.radians(state[2])
    if abs(curvature) < 1e-12:
        return (
            float(state[0] + step_length * math.cos(theta)),
            float(state[1] + step_length * math.sin(theta)),
            wrap_angle_degrees(state[2]),
        )
    next_theta = theta + curvature * step_length
    return (
        float(state[0] + (math.sin(next_theta) - math.sin(theta)) / curvature),
        float(state[1] - (math.cos(next_theta) - math.cos(theta)) / curvature),
        wrap_angle_degrees(math.degrees(next_theta)),
    )


def sample_kinematic_transition(
    start: tuple[float, float, float],
    curvature: float,
    step_length: float,
    sample_step: float,
) -> np.ndarray:
    points = [start]
    direction = 1.0 if step_length >= 0.0 else -1.0
    total_length = abs(step_length)
    traveled = 0.0
    current = start
    while traveled < total_length - 1e-9:
        step = direction * min(sample_step, total_length - traveled)
        current = kinematic_step_state(current, curvature, step)
        points.append(current)
        traveled += abs(step)
    return np.asarray(points, dtype=float)


def reconstruct_lattice_path(
    end_state: tuple[int, int, int],
    parent: np.ndarray,
    pose_x: np.ndarray,
    pose_y: np.ndarray,
    pose_theta: np.ndarray,
) -> np.ndarray:
    cells = [end_state]
    current = end_state
    while parent[current][0] >= 0:
        previous = parent[current]
        current = (int(previous[0]), int(previous[1]), int(previous[2]))
        cells.append(current)
    cells.reverse()
    points = [
        (
            float(pose_x[cell]),
            float(pose_y[cell]),
            wrap_angle_degrees(math.degrees(float(pose_theta[cell]))),
        )
        for cell in cells
    ]
    return np.asarray(points, dtype=float)


def plan_hybrid_kinematic_edge_path(
    node_a: VGraphNode,
    node_b: VGraphNode,
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    max_edge_length: float,
    vehicle_min_turn_radius: float,
    vehicle_edge_sample_step: float,
    vehicle_edge_max_expansions: int,
    vehicle_allow_reverse: bool,
) -> tuple[np.ndarray | None, str]:
    theta_centers = centers(theta_edges)
    start_cell = state_to_cell(node_a.state, x_edges, y_edges, theta_centers)
    goal_cell = state_to_cell(node_b.state, x_edges, y_edges, theta_centers)
    if start_cell is None or goal_cell is None:
        return None, "outside"

    for state, label in ((node_a.state, "start"), (node_b.state, "goal")):
        valid, reason = is_vgraph_state_valid(state, full_traversable, known_xy, x_edges, y_edges, theta_centers)
        if not valid:
            return None, f"{label}_{reason}"

    xy_spacing = min(abs(float(x_edges[1] - x_edges[0])), abs(float(y_edges[1] - y_edges[0])))
    theta_spacing = abs(float(theta_edges[1] - theta_edges[0]))
    sample_step = min(vehicle_edge_sample_step, 0.5 * xy_spacing)

    direct_path, direct_reason, direct_length = direct_dubins_edge_path(
        node_a.state,
        node_b.state,
        full_traversable,
        known_xy,
        x_edges,
        y_edges,
        theta_centers,
        vehicle_min_turn_radius,
        sample_step,
        max_edge_length,
    )
    if direct_path is not None:
        return direct_path, ""

    shape = full_traversable.shape
    g_score = np.full(shape, np.inf)
    visited = np.zeros(shape, dtype=bool)
    parent = np.full(shape + (3,), -1, dtype=np.int32)
    pose_x = np.full(shape, np.nan)
    pose_y = np.full(shape, np.nan)
    pose_theta = np.full(shape, np.nan)

    def heuristic(state: tuple[float, float, float]) -> float:
        xy_cost = math.hypot(state[0] - node_b.state[0], state[1] - node_b.state[1])
        theta_cost = math.radians(abs(shortest_angle_delta(state[2], node_b.state[2]))) * vehicle_min_turn_radius
        return xy_cost + 0.2 * theta_cost

    def try_goal_connector(
        current_cell: tuple[int, int, int],
        current_state: tuple[float, float, float],
    ) -> tuple[np.ndarray | None, str]:
        xy_to_goal = math.hypot(current_state[0] - node_b.state[0], current_state[1] - node_b.state[1])
        theta_to_goal = abs(shortest_angle_delta(current_state[2], node_b.state[2]))
        if current_cell != goal_cell and (xy_to_goal > 3.0 * vehicle_min_turn_radius + 2.0 * xy_spacing or theta_to_goal > 150.0):
            return None, ""
        prefix = reconstruct_lattice_path(current_cell, parent, pose_x, pose_y, pose_theta)
        connector, reason, connector_length = direct_dubins_edge_path(
            current_state,
            node_b.state,
            full_traversable,
            known_xy,
            x_edges,
            y_edges,
            theta_centers,
            vehicle_min_turn_radius,
            sample_step,
            max_edge_length,
        )
        if connector is None:
            return None, reason
        total_length = vgraph_path_cost(prefix, x_edges) + connector_length
        if max_edge_length > 0.0 and total_length > max_edge_length:
            return None, "too_long"
        if len(prefix) <= 1:
            return connector, ""
        return np.vstack((prefix, connector[1:])), ""

    pose_x[start_cell] = float(node_a.state[0])
    pose_y[start_cell] = float(node_a.state[1])
    pose_theta[start_cell] = math.radians(float(node_a.state[2]))
    g_score[start_cell] = 0.0
    frontier: list[tuple[float, tuple[int, int, int]]] = [(heuristic(node_a.state), start_cell)]

    max_curvature = 1.0 / vehicle_min_turn_radius
    curvatures = (-max_curvature, -0.5 * max_curvature, 0.0, 0.5 * max_curvature, max_curvature)
    primitive_step = max(0.5 * xy_spacing, 2.0 * vehicle_min_turn_radius * math.radians(theta_spacing))
    step_lengths = (primitive_step, -primitive_step) if vehicle_allow_reverse else (primitive_step,)
    expansions = 0
    last_reason = direct_reason

    while frontier and expansions < vehicle_edge_max_expansions:
        _, current_cell = heapq.heappop(frontier)
        if visited[current_cell]:
            continue
        visited[current_cell] = True
        expansions += 1

        current_state = (
            float(pose_x[current_cell]),
            float(pose_y[current_cell]),
            wrap_angle_degrees(math.degrees(float(pose_theta[current_cell]))),
        )
        connected, reason = try_goal_connector(current_cell, current_state)
        if connected is not None:
            return connected, ""
        if reason:
            last_reason = reason

        for step_length in step_lengths:
            for curvature in curvatures:
                transition = sample_kinematic_transition(current_state, curvature, step_length, sample_step)
                reason = validate_kinematic_path(
                    transition[1:],
                    full_traversable,
                    known_xy,
                    x_edges,
                    y_edges,
                    theta_centers,
                )
                if reason:
                    last_reason = reason
                    continue
                next_state = tuple(float(value) for value in transition[-1])
                next_cell = state_to_cell(next_state, x_edges, y_edges, theta_centers)
                if next_cell is None:
                    last_reason = "kinematic_outside"
                    continue
                if next_cell == current_cell or visited[next_cell]:
                    continue
                reverse_penalty = 1.25 if step_length < 0.0 else 1.0
                candidate_score = g_score[current_cell] + abs(step_length) * reverse_penalty * (
                    1.0 + 0.05 * abs(curvature) / max_curvature
                )
                if candidate_score >= g_score[next_cell]:
                    continue
                parent[next_cell] = current_cell
                g_score[next_cell] = candidate_score
                pose_x[next_cell] = next_state[0]
                pose_y[next_cell] = next_state[1]
                pose_theta[next_cell] = math.radians(next_state[2])
                heapq.heappush(frontier, (candidate_score + heuristic(next_state), next_cell))

    if expansions >= vehicle_edge_max_expansions:
        return None, "kinematic_expansion_limit"
    return None, last_reason or "no_kinematic_path"


def plan_vgraph_edge_path(
    node_a: VGraphNode,
    node_b: VGraphNode,
    full_traversable: np.ndarray,
    known_xy: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    max_edge_length: float,
    vehicle_min_turn_radius: float,
    vehicle_edge_sample_step: float,
    vehicle_edge_max_expansions: int,
    vehicle_allow_reverse: bool,
) -> tuple[np.ndarray | None, str]:
    if vehicle_min_turn_radius <= 0.0:
        return None, "invalid_turn_radius"
    theta_centers = centers(theta_edges)
    xy_spacing = min(abs(float(x_edges[1] - x_edges[0])), abs(float(y_edges[1] - y_edges[0])))
    sample_step = min(vehicle_edge_sample_step, 0.5 * xy_spacing)
    direct_path, direct_reason, _ = direct_dubins_edge_path(
        node_a.state,
        node_b.state,
        full_traversable,
        known_xy,
        x_edges,
        y_edges,
        theta_centers,
        vehicle_min_turn_radius,
        sample_step,
        max_edge_length,
    )
    if direct_path is not None:
        return direct_path, ""
    if node_a.kind != "odom":
        return None, direct_reason
    return plan_hybrid_kinematic_edge_path(
        node_a,
        node_b,
        full_traversable,
        known_xy,
        x_edges,
        y_edges,
        theta_edges,
        max_edge_length,
        vehicle_min_turn_radius,
        vehicle_edge_sample_step,
        vehicle_edge_max_expansions,
        vehicle_allow_reverse,
    )


def vgraph_path_cost(path: np.ndarray, x_edges: np.ndarray) -> float:
    if len(path) <= 1:
        return 0.0
    return float(
        sum(
            vgraph_state_distance(tuple(path[index - 1]), tuple(path[index]), x_edges)
            for index in range(1, len(path))
        )
    )


def assemble_vgraph_route_path(
    route_node_ids: list[int],
    edge_paths: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    if not route_node_ids:
        return np.empty((0, 3), dtype=float)
    parts: list[np.ndarray] = []
    for node_a, node_b in zip(route_node_ids[:-1], route_node_ids[1:]):
        edge_path = edge_paths.get((node_a, node_b))
        if edge_path is None:
            return np.empty((0, 3), dtype=float)
        if parts:
            parts.append(edge_path[1:])
        else:
            parts.append(edge_path)
    if not parts:
        return np.empty((0, 3), dtype=float)
    return np.vstack(parts)


def shortest_vgraph_paths(
    nodes: list[VGraphNode],
    edges: list[tuple[int, int]],
    start_id: int,
    edge_costs: dict[tuple[int, int], float],
) -> tuple[dict[int, float], dict[int, int | None]]:
    adjacency: dict[int, list[tuple[int, float]]] = {node.id: [] for node in nodes}
    for node_a, node_b in edges:
        cost = edge_costs[(node_a, node_b)]
        adjacency[node_a].append((node_b, cost))

    distance = {node.id: math.inf for node in nodes}
    parent: dict[int, int | None] = {node.id: None for node in nodes}
    distance[start_id] = 0.0
    queue: list[tuple[float, int]] = [(0.0, start_id)]
    while queue:
        current_distance, current_id = heapq.heappop(queue)
        if current_distance > distance[current_id]:
            continue
        for neighbor_id, edge_cost in adjacency[current_id]:
            candidate_distance = current_distance + edge_cost
            if candidate_distance < distance[neighbor_id]:
                distance[neighbor_id] = candidate_distance
                parent[neighbor_id] = current_id
                heapq.heappush(queue, (candidate_distance, neighbor_id))
    return distance, parent


def reconstruct_vgraph_route(parent: dict[int, int | None], target_id: int) -> list[int]:
    route = [target_id]
    current = target_id
    while parent[current] is not None:
        current = int(parent[current])
        route.append(current)
    route.reverse()
    return route


def next_route_node_id(route_node_ids: list[int]) -> int | None:
    if len(route_node_ids) < 2:
        return None
    return route_node_ids[1]


def build_vgraph_plan(
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    current_pose: np.ndarray,
    goal: tuple[float, ...],
    goal_reach_radius: float,
    known_xy: np.ndarray,
    frontier_candidates: int,
    frontier_goal_weight: float,
    approx_epsilon: float,
    min_separation_cells: int,
    max_edge_length: float,
    vehicle_min_turn_radius: float,
    vehicle_edge_sample_step: float,
    vehicle_edge_max_expansions: int,
    vehicle_allow_reverse: bool,
) -> tuple[VGraphSnapshot, list[VGraphCandidate]]:
    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    theta_centers = centers(theta_edges)
    traversable_xy = np.any(full_traversable, axis=2)
    valid_xy = known_xy & traversable_xy
    theta_restricted_xy = known_xy & (np.mean(full_traversable, axis=2) < 1.0)
    frontier_xy = compute_frontier_mask(known_xy, traversable_xy)
    goal_xy = (float(goal[0]), float(goal[1]))

    nodes: list[VGraphNode] = []
    odom_xy_cell = xy_to_cell((float(current_pose[0]), float(current_pose[1])), x_edges, y_edges)
    if odom_xy_cell is None:
        odom_xy_cell = (
            terrain.nearest_center_index(x_centers, float(current_pose[0])),
            terrain.nearest_center_index(y_centers, float(current_pose[1])),
        )
    odom_theta_index = nearest_traversable_theta_index(
        full_traversable,
        odom_xy_cell,
        theta_centers,
        float(current_pose[2]),
    )
    if odom_theta_index is None:
        snapshot = VGraphSnapshot([], [], {}, [], None, None, [], [], "odom state is not traversable")
        return snapshot, []
    add_vgraph_node(
        nodes,
        "odom",
        (odom_xy_cell[0], odom_xy_cell[1], odom_theta_index),
        (float(current_pose[0]), float(current_pose[1]), float(theta_centers[odom_theta_index])),
        full_traversable,
        known_xy,
        0,
    )

    goal_node_ids: list[int] = []
    goal_bounds_cell = xy_to_cell(goal_xy, x_edges, y_edges)
    goal_cell = (
        terrain.nearest_center_index(x_centers, goal_xy[0]),
        terrain.nearest_center_index(y_centers, goal_xy[1]),
    )
    if goal_bounds_cell is not None:
        xy_spacing = min(abs(float(x_edges[1] - x_edges[0])), abs(float(y_edges[1] - y_edges[0])))
        goal_radius_cells = max(0, int(math.ceil(goal_reach_radius / max(xy_spacing, 1e-9))))
        goal_region_cells: list[tuple[float, tuple[int, int]]] = []
        for di in range(-goal_radius_cells, goal_radius_cells + 1):
            for dj in range(-goal_radius_cells, goal_radius_cells + 1):
                cell = (goal_cell[0] + di, goal_cell[1] + dj)
                if not cell_in_bounds(cell, valid_xy.shape) or not valid_xy[cell]:
                    continue
                point = cell_to_xy(cell, x_centers, y_centers)
                distance_to_goal = math.hypot(point[0] - goal_xy[0], point[1] - goal_xy[1])
                if distance_to_goal <= goal_reach_radius + 0.5 * xy_spacing:
                    goal_region_cells.append((distance_to_goal, cell))

        for distance_to_goal, cell in sorted(goal_region_cells, key=lambda item: item[0]):
            point = cell_to_xy(cell, x_centers, y_centers)
            goal_theta_targets = [
                bearing_degrees((float(current_pose[0]), float(current_pose[1])), point),
                bearing_degrees(point, goal_xy),
                float(current_pose[2]),
                0.0,
                90.0,
                180.0,
                270.0,
            ]
            theta_count = 4 if cell == goal_cell else 2
            for theta_index in candidate_theta_indices_for_cell(
                full_traversable,
                cell,
                theta_centers,
                goal_theta_targets,
                theta_count,
            ):
                node_id = add_vgraph_node(
                    nodes,
                    "goal",
                    (cell[0], cell[1], theta_index),
                    cell_to_state((cell[0], cell[1], theta_index), x_centers, y_centers, theta_centers),
                    full_traversable,
                    known_xy,
                    min_separation_cells,
                )
                if node_id is not None:
                    goal_node_ids.append(node_id)
                    if len(goal_node_ids) >= DEFAULT_VGRAPH_MAX_GOAL_NODES:
                        break
            if len(goal_node_ids) >= DEFAULT_VGRAPH_MAX_GOAL_NODES:
                break

    for point in sorted_frontier_points(
        frontier_xy,
        x_centers,
        y_centers,
        current_pose,
        goal_xy,
        min(frontier_candidates, 30),
        frontier_goal_weight,
    ):
        cell = xy_to_cell(point, x_edges, y_edges)
        if cell is None:
            continue
        theta_targets = [
            bearing_degrees((float(current_pose[0]), float(current_pose[1])), point),
            bearing_degrees(point, goal_xy),
            float(current_pose[2]),
        ]
        for theta_index in candidate_theta_indices_for_cell(full_traversable, cell, theta_centers, theta_targets, 1):
            add_vgraph_node(
                nodes,
                "frontier",
                (cell[0], cell[1], theta_index),
                cell_to_state((cell[0], cell[1], theta_index), x_centers, y_centers, theta_centers),
                full_traversable,
                known_xy,
                min_separation_cells,
            )

    contour_cells = extract_vgraph_contour_cells(
        theta_restricted_xy,
        valid_xy,
        approx_epsilon,
        min_separation_cells,
    )
    for cell in contour_cells:
        point = cell_to_xy(cell, x_centers, y_centers)
        theta_targets = [
            bearing_degrees((float(current_pose[0]), float(current_pose[1])), point),
            bearing_degrees(point, goal_xy),
            float(current_pose[2]),
        ]
        for theta_index in candidate_theta_indices_for_cell(full_traversable, cell, theta_centers, theta_targets, 1):
            add_vgraph_node(
                nodes,
                "terrain_contour",
                (cell[0], cell[1], theta_index),
                cell_to_state((cell[0], cell[1], theta_index), x_centers, y_centers, theta_centers),
                full_traversable,
                known_xy,
                min_separation_cells,
            )

    edges: list[tuple[int, int]] = []
    edge_paths: dict[tuple[int, int], np.ndarray] = {}
    edge_costs: dict[tuple[int, int], float] = {}
    rejected_edges: list[tuple[int, int, str]] = []
    edge_pairs: set[tuple[int, int]] = set()
    for index_a, node_a in enumerate(nodes):
        neighbor_order = sorted(
            (
                (vgraph_state_distance(node_a.state, node_b.state, x_edges), index_b)
                for index_b, node_b in enumerate(nodes)
                if index_b != index_a
            ),
            key=lambda item: item[0],
        )
        for _, index_b in neighbor_order[:DEFAULT_VGRAPH_K_NEIGHBORS]:
            edge_pairs.add((index_a, index_b))

    for index_a, index_b in sorted(edge_pairs):
        edge_path, reason = plan_vgraph_edge_path(
            nodes[index_a],
            nodes[index_b],
            full_traversable,
            known_xy,
            x_edges,
            y_edges,
            theta_edges,
            max_edge_length,
            vehicle_min_turn_radius,
            vehicle_edge_sample_step,
            vehicle_edge_max_expansions,
            vehicle_allow_reverse,
        )
        if edge_path is not None:
            edges.append((nodes[index_a].id, nodes[index_b].id))
            edge_paths[(nodes[index_a].id, nodes[index_b].id)] = edge_path
            edge_costs[(nodes[index_a].id, nodes[index_b].id)] = vgraph_path_cost(edge_path, x_edges)
        elif len(rejected_edges) < 500:
            rejected_edges.append((nodes[index_a].id, nodes[index_b].id, reason))

    distance, parent = shortest_vgraph_paths(nodes, edges, 0, edge_costs)
    candidates: list[VGraphCandidate] = []

    for goal_node_id in goal_node_ids:
        if math.isfinite(distance[goal_node_id]):
            route = reconstruct_vgraph_route(parent, goal_node_id)
            route_path = assemble_vgraph_route_path(route, edge_paths)
            if len(route_path) > 0:
                candidates.append(VGraphCandidate(goal_node_id, route, route_path, distance[goal_node_id]))

    frontier_scores: list[tuple[float, VGraphNode]] = []
    current_goal_dist = math.hypot(current_pose[0] - goal_xy[0], current_pose[1] - goal_xy[1])
    for node in nodes:
        if node.kind != "frontier" or not math.isfinite(distance[node.id]):
            continue
        goal_dist = math.hypot(node.xy[0] - goal_xy[0], node.xy[1] - goal_xy[1])
        away_penalty = max(0.0, goal_dist - current_goal_dist)
        frontier_scores.append((distance[node.id] + frontier_goal_weight * goal_dist + 4.0 * away_penalty, node))

    for score, node in sorted(frontier_scores, key=lambda item: item[0]):
        route = reconstruct_vgraph_route(parent, node.id)
        route_path = assemble_vgraph_route_path(route, edge_paths)
        if len(route_path) > 0:
            candidates.append(VGraphCandidate(node.id, route, route_path, score))

    if not candidates:
        status = "no reachable V-graph target"
        route_node_ids: list[int] = []
        route_path = None
        selected_node_id = None
    elif nodes[candidates[0].target_node_id].kind == "goal":
        status = "V-graph route to goal"
        route_node_ids = candidates[0].route_node_ids
        route_path = candidates[0].route_path
        selected_node_id = next_route_node_id(route_node_ids)
    else:
        status = "V-graph route to frontier"
        route_node_ids = candidates[0].route_node_ids
        route_path = candidates[0].route_path
        selected_node_id = next_route_node_id(route_node_ids)

    snapshot = VGraphSnapshot(
        nodes=nodes,
        edges=edges,
        edge_paths=edge_paths,
        route_node_ids=route_node_ids,
        route_path=route_path,
        selected_node_id=selected_node_id,
        rejected_edges=rejected_edges,
        rejected_targets=[],
        status=status,
    )
    return snapshot, candidates


def run_exploration(
    cones: tuple[terrain.ConeSpec, terrain.ConeSpec],
    plane_half_extent: float,
    threshold: float,
    grid_size: int,
    theta_samples: int,
    start: tuple[float, float, float],
    goal: tuple[float, ...],
    sensor_radius: float,
    goal_reach_radius: float,
    execute_spatial_steps: int,
    max_iterations: int,
    frontier_candidates: int,
    frontier_goal_weight: float,
    planner: str,
    vgraph_approx_epsilon: float,
    vgraph_min_node_separation_cells: int,
    vgraph_max_edge_length: float,
    vehicle_min_turn_radius: float,
    vehicle_edge_sample_step: float,
    vehicle_edge_max_expansions: int,
    vehicle_allow_reverse: bool,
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

    def snapshot_builder(pose: np.ndarray, observed_known_xy: np.ndarray) -> VGraphSnapshot | None:
        if planner != "vgraph":
            return None
        snapshot, _ = build_vgraph_plan(
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            pose,
            tuple(goal),
            goal_reach_radius,
            observed_known_xy,
            frontier_candidates,
            frontier_goal_weight,
            vgraph_approx_epsilon,
            vgraph_min_node_separation_cells,
            vgraph_max_edge_length,
            vehicle_min_turn_radius,
            vehicle_edge_sample_step,
            vehicle_edge_max_expansions,
            vehicle_allow_reverse,
        )
        return snapshot

    frontier_xy = compute_frontier_mask(known_xy, traversable_xy)
    record_frame(
        frames,
        current_pose,
        known_xy,
        traversable_xy,
        0,
        goal_xy,
        "start",
        0,
        snapshot_builder(current_pose, known_xy),
    )
    status = "max iterations reached"
    reached_goal = False
    iterations_done = 0

    for iteration in range(max_iterations):
        iterations_done = iteration + 1
        known_traversable = full_traversable & known_xy[:, :, None]

        if in_goal_region(current_pose, goal_xy, goal_reach_radius, x_edges, y_edges, x_centers, y_centers):
            reached_goal = True
            status = "goal region reached"
            break

        if planner == "legacy-frontier":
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
            frontier_goal = goal_xy
            for candidate_goal in candidates:
                try:
                    selected_path = find_known_path(
                        known_traversable,
                        x_edges,
                        y_edges,
                        theta_edges,
                        tuple(current_pose),
                        candidate_goal,
                        plane_half_extent,
                    )
                    frontier_goal = candidate_goal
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
            if in_goal_region(current_pose, goal_xy, goal_reach_radius, x_edges, y_edges, x_centers, y_centers):
                reached_goal = True
                status = "goal region reached"
                break
            continue

        vgraph_snapshot, vgraph_candidates = build_vgraph_plan(
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            current_pose,
            tuple(goal),
            goal_reach_radius,
            known_xy,
            frontier_candidates,
            frontier_goal_weight,
            vgraph_approx_epsilon,
            vgraph_min_node_separation_cells,
            vgraph_max_edge_length,
            vehicle_min_turn_radius,
            vehicle_edge_sample_step,
            vehicle_edge_max_expansions,
            vehicle_allow_reverse,
        )
        if frames:
            frames[-1].vgraph = vgraph_snapshot
            frames[-1].iteration = iterations_done

        if not vgraph_candidates:
            status = vgraph_snapshot.status
            break

        node_by_id = {node.id: node for node in vgraph_snapshot.nodes}
        selected_segment = None
        selected_goal = goal_xy
        selected_mode = "vgraph-node"
        selected_kind = "none"

        for candidate in vgraph_candidates:
            selected_node_id = next_route_node_id(candidate.route_node_ids)
            if selected_node_id is None or selected_node_id not in node_by_id:
                continue
            selected_node = node_by_id[selected_node_id]
            target_node = node_by_id[candidate.target_node_id]
            vgraph_snapshot.route_node_ids = candidate.route_node_ids
            vgraph_snapshot.route_path = candidate.route_path
            vgraph_snapshot.selected_node_id = selected_node_id
            vgraph_snapshot.status = f"trying {target_node.kind} route via node {selected_node.id}"
            if frames:
                frames[-1].vgraph = vgraph_snapshot
                frames[-1].active_goal_xy = selected_node.xy
                frames[-1].mode = "vgraph-plan"

            segment = candidate.route_path if node_by_id[candidate.target_node_id].kind == "goal" else prefix_by_spatial_steps(
                candidate.route_path,
                execute_spatial_steps,
            )
            if len(segment) <= 1:
                vgraph_snapshot.rejected_targets.append(
                    f"node {target_node.id} {target_node.kind}: no progress"
                )
                continue

            selected_segment = segment
            selected_goal = selected_node.xy
            selected_kind = target_node.kind
            selected_mode = "vgraph-goal" if target_node.kind == "goal" else "vgraph-node"
            vgraph_snapshot.status = f"selected {target_node.kind} route via node {selected_node.id}"
            break

        if selected_segment is None:
            status = "no reachable V-graph node"
            vgraph_snapshot.status = status
            break

        path, current_pose = execute_segment(
            path,
            selected_segment,
            known_xy,
            x_centers,
            y_centers,
            traversable_xy,
            sensor_radius,
            frames,
            selected_goal,
            selected_mode,
            iterations_done,
            lambda _pose, _known_xy: vgraph_snapshot,
        )
        if in_goal_region(current_pose, goal_xy, goal_reach_radius, x_edges, y_edges, x_centers, y_centers):
            reached_goal = True
            status = "goal reached" if selected_kind == "goal" else "goal region reached"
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


def draw_vgraph_debug_animation(
    gif_output: Path,
    mp4_output: Path | None,
    result: ExplorationResult,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    traversable_xy: np.ndarray,
    cones: tuple[terrain.ConeSpec, terrain.ConeSpec],
    plane_half_extent: float,
    sensor_radius: float,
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
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    frame_indices = sample_frame_indices(len(result.frames), stride, max_frames)
    if not frame_indices:
        raise ValueError("No exploration frames are available for animation.")

    x_centers = centers(x_edges)
    y_centers = centers(y_edges)
    theta_centers = centers(theta_edges)
    theta_indices = np.arange(0, len(theta_centers), max(1, theta_stride), dtype=int)
    if theta_indices[-1] != len(theta_centers) - 1:
        theta_indices = np.append(theta_indices, len(theta_centers) - 1)

    axis = np.linspace(-plane_half_extent, plane_half_extent, 72)
    x_grid, y_grid = np.meshgrid(axis, axis, indexing="ij")
    z_grid = terrain.scene_height(x_grid, y_grid, cones)
    max_height = max(cone.height for cone in cones)
    cmap = ListedColormap(["#d8d8d8", "#a7dba0", "#ef8a8a", "#f5d45c"])

    fig = plt.figure(figsize=(16.0, 7.0), dpi=120)
    grid = fig.add_gridspec(1, 3, width_ratios=(1.05, 1.0, 1.0))
    map_ax = fig.add_subplot(grid[0, 0])
    xyz_ax = fig.add_subplot(grid[0, 1], projection="3d", computed_zorder=False)
    xytheta_ax = fig.add_subplot(grid[0, 2], projection="3d", computed_zorder=False)

    initial_frame = result.frames[frame_indices[0]]
    map_image = map_ax.imshow(
        frame_state(initial_frame, traversable_xy).T,
        origin="lower",
        extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=3,
    )
    edge_collection = LineCollection([], colors="#6d737c", linewidths=0.85, alpha=0.46, zorder=3)
    map_ax.add_collection(edge_collection)
    (route_line,) = map_ax.plot([], [], color="#f28e2b", linewidth=2.5, zorder=6)
    (map_path_line,) = map_ax.plot([], [], color="#1f5fbf", linewidth=2.0, zorder=5)
    (map_goal_line,) = map_ax.plot([], [], color="#111111", linestyle="--", linewidth=1.0, zorder=4)
    frontier_nodes = map_ax.scatter([], [], color="#f1c232", s=24, edgecolors="#8a6f00", linewidths=0.35, label="frontier", zorder=7)
    contour_nodes = map_ax.scatter([], [], color="#8e44ad", s=25, edgecolors="#ffffff", linewidths=0.25, label="terrain contour", zorder=7)
    goal_nodes = map_ax.scatter([], [], color="#111111", marker="*", s=92, label="goal node", zorder=8)
    selected_node = map_ax.scatter([], [], facecolors="none", edgecolors="#ff5a00", s=140, linewidths=1.9, label="selected", zorder=9)
    map_robot = map_ax.scatter([], [], color="#f28e2b", s=70, edgecolors="#ffffff", linewidths=0.45, zorder=10)
    map_ax.scatter([start[0]], [start[1]], color="#0b2f6b", s=42, label="start", zorder=8)
    map_ax.scatter([goal[0]], [goal[1]], color="#111111", marker="*", s=92, zorder=8)
    sensor_circle = Circle((initial_frame.pose[0], initial_frame.pose[1]), sensor_radius, fill=False, color="#2f6fdd", linewidth=1.25)
    map_ax.add_patch(sensor_circle)
    map_ax.set_xlim(x_edges[0], x_edges[-1])
    map_ax.set_ylim(y_edges[0], y_edges[-1])
    map_ax.set_aspect("equal", adjustable="box")
    map_ax.set_xlabel("X")
    map_ax.set_ylabel("Y")
    map_ax.legend(loc="upper right", fontsize=7)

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
    (xyz_path_line,) = xyz_ax.plot([], [], [], color="#1f5fbf", linewidth=2.15, zorder=10)
    (xyz_robot_line,) = xyz_ax.plot([], [], [], color="#f28e2b", marker="o", markersize=7.0, zorder=11)
    xyz_ax.scatter([start[0]], [start[1]], terrain.scene_height(np.array([start[0]]), np.array([start[1]]), cones), color="#0b2f6b", s=34)
    xyz_ax.scatter([goal[0]], [goal[1]], terrain.scene_height(np.array([goal[0]]), np.array([goal[1]]), cones), color="#111111", marker="*", s=68)
    xyz_ax.set_xlim(-plane_half_extent, plane_half_extent)
    xyz_ax.set_ylim(-plane_half_extent, plane_half_extent)
    xyz_ax.set_zlim(0.0, max_height * 1.18)
    xyz_ax.set_xlabel("X")
    xyz_ax.set_ylabel("Y")
    xyz_ax.set_zlabel("Z")
    xyz_ax.set_box_aspect((1.0, 1.0, max_height / (2.0 * plane_half_extent)))
    xyz_ax.view_init(elev=26.0, azim=-52.0)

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
    known_scatter = xytheta_ax.scatter(
        known_x,
        known_y,
        known_theta,
        color="#73b77a",
        s=3,
        alpha=0.15,
        depthshade=False,
        label="known traversable",
        zorder=2,
    )
    frontier_scatter = xytheta_ax.scatter(
        frontier_x,
        frontier_y,
        frontier_theta,
        color="#f1c232",
        s=4,
        alpha=0.32,
        depthshade=False,
        label="frontier",
        zorder=3,
    )
    (xytheta_path_line,) = xytheta_ax.plot([], [], [], color="#1f5fbf", linewidth=2.0, zorder=8)
    (xytheta_robot_line,) = xytheta_ax.plot([], [], [], color="#f28e2b", marker="o", markersize=7.0, zorder=10)
    xytheta_vgraph_edges = Line3DCollection([], colors="#6d737c", linewidths=0.65, alpha=0.22)
    xytheta_ax.add_collection3d(xytheta_vgraph_edges)
    (xytheta_vgraph_route,) = xytheta_ax.plot([], [], [], color="#f28e2b", linewidth=2.4, zorder=9)
    frontier_state_nodes = xytheta_ax.scatter(
        [],
        [],
        [],
        color="#f1c232",
        s=18,
        alpha=0.9,
        depthshade=False,
        label="V-frontier",
        zorder=9,
    )
    contour_state_nodes = xytheta_ax.scatter(
        [],
        [],
        [],
        color="#8e44ad",
        s=18,
        alpha=0.9,
        depthshade=False,
        label="V-contour",
        zorder=9,
    )
    goal_state_nodes = xytheta_ax.scatter(
        [],
        [],
        [],
        color="#111111",
        marker="*",
        s=64,
        depthshade=False,
        label="V-goal",
        zorder=10,
    )
    selected_state_node = xytheta_ax.scatter(
        [],
        [],
        [],
        facecolors="none",
        edgecolors="#ff5a00",
        s=120,
        linewidths=1.6,
        depthshade=False,
        label="V-selected",
        zorder=11,
    )
    (xytheta_active_line,) = xytheta_ax.plot(
        [initial_frame.active_goal_xy[0], initial_frame.active_goal_xy[0]],
        [initial_frame.active_goal_xy[1], initial_frame.active_goal_xy[1]],
        [0.0, 360.0],
        color="#f28e2b",
        linestyle="--",
        linewidth=1.1,
        zorder=7,
    )
    xytheta_ax.plot([goal[0], goal[0]], [goal[1], goal[1]], [0.0, 360.0], color="#111111", linewidth=1.3, zorder=6)
    xytheta_ax.set_xlim(-plane_half_extent, plane_half_extent)
    xytheta_ax.set_ylim(-plane_half_extent, plane_half_extent)
    xytheta_ax.set_zlim(0.0, 360.0)
    xytheta_ax.set_zticks([0, 90, 180, 270, 360])
    xytheta_ax.set_xlabel("X")
    xytheta_ax.set_ylabel("Y")
    xytheta_ax.set_zlabel("Theta")
    xytheta_ax.set_box_aspect((1.0, 1.0, 1.16))
    xytheta_ax.view_init(elev=24.0, azim=-58.0)
    xytheta_ax.legend(loc="upper left", fontsize=7)

    empty_offsets = np.empty((0, 2), dtype=float)
    empty_state_offsets = np.empty((0, 3), dtype=float)

    def snapshot_offsets(snapshot: VGraphSnapshot | None, kind: str) -> np.ndarray:
        if snapshot is None:
            return empty_offsets
        points = [node.xy for node in snapshot.nodes if node.kind == kind]
        if not points:
            return empty_offsets
        return np.asarray(points, dtype=float)

    def snapshot_edge_segments(snapshot: VGraphSnapshot | None) -> list[list[tuple[float, float]]]:
        if snapshot is None:
            return []
        return [
            [(float(state[0]), float(state[1])) for state in edge_path]
            for edge_path in snapshot.edge_paths.values()
            if len(edge_path) > 1
        ]

    def snapshot_state_offsets(snapshot: VGraphSnapshot | None, kind: str) -> np.ndarray:
        if snapshot is None:
            return empty_state_offsets
        points = [node.state for node in snapshot.nodes if node.kind == kind]
        if not points:
            return empty_state_offsets
        return np.asarray(points, dtype=float)

    def snapshot_edge_segments_3d(snapshot: VGraphSnapshot | None) -> list[list[tuple[float, float, float]]]:
        if snapshot is None:
            return []
        return [
            [(float(state[0]), float(state[1]), float(state[2])) for state in edge_path]
            for edge_path in snapshot.edge_paths.values()
            if len(edge_path) > 1
        ]

    def snapshot_route_xy(snapshot: VGraphSnapshot | None) -> np.ndarray:
        if snapshot is None:
            return empty_offsets
        if snapshot.route_path is None or len(snapshot.route_path) == 0:
            return empty_offsets
        return np.asarray(snapshot.route_path[:, :2], dtype=float)

    def snapshot_route_state(snapshot: VGraphSnapshot | None) -> np.ndarray:
        if snapshot is None:
            return empty_state_offsets
        if snapshot.route_path is None or len(snapshot.route_path) == 0:
            return empty_state_offsets
        return np.asarray(snapshot.route_path, dtype=float)

    def selected_offset(snapshot: VGraphSnapshot | None) -> np.ndarray:
        if snapshot is None or snapshot.selected_node_id is None:
            return empty_offsets
        node_by_id = {node.id: node for node in snapshot.nodes}
        node = node_by_id.get(snapshot.selected_node_id)
        if node is None:
            return empty_offsets
        return np.asarray([node.xy], dtype=float)

    def selected_state_offset(snapshot: VGraphSnapshot | None) -> np.ndarray:
        if snapshot is None or snapshot.selected_node_id is None:
            return empty_state_offsets
        node_by_id = {node.id: node for node in snapshot.nodes}
        node = node_by_id.get(snapshot.selected_node_id)
        if node is None:
            return empty_state_offsets
        return np.asarray([node.state], dtype=float)

    def set_3d_offsets(scatter, offsets: np.ndarray) -> None:
        if len(offsets) == 0:
            scatter._offsets3d = ([], [], [])
        else:
            scatter._offsets3d = (offsets[:, 0], offsets[:, 1], offsets[:, 2])

    def update(frame_number: int):
        frame = result.frames[frame_indices[frame_number]]
        snapshot = frame.vgraph
        path_so_far = result.path[: frame.path_index + 1]
        path_z = terrain.scene_height(path_so_far[:, 0], path_so_far[:, 1], cones)
        robot_z = terrain.scene_height(np.array([frame.pose[0]]), np.array([frame.pose[1]]), cones)

        map_image.set_data(frame_state(frame, traversable_xy).T)
        edge_collection.set_segments(snapshot_edge_segments(snapshot))
        route_xy = snapshot_route_xy(snapshot)
        route_line.set_data(route_xy[:, 0], route_xy[:, 1]) if len(route_xy) else route_line.set_data([], [])
        map_path_line.set_data(path_so_far[:, 0], path_so_far[:, 1])
        map_goal_line.set_data([frame.pose[0], frame.active_goal_xy[0]], [frame.pose[1], frame.active_goal_xy[1]])
        frontier_nodes.set_offsets(snapshot_offsets(snapshot, "frontier"))
        contour_nodes.set_offsets(snapshot_offsets(snapshot, "terrain_contour"))
        goal_nodes.set_offsets(snapshot_offsets(snapshot, "goal"))
        selected_node.set_offsets(selected_offset(snapshot))
        map_robot.set_offsets([[frame.pose[0], frame.pose[1]]])
        sensor_circle.center = (frame.pose[0], frame.pose[1])
        rejected_count = 0 if snapshot is None else len(snapshot.rejected_targets)
        status = "no V-graph" if snapshot is None else snapshot.status
        map_ax.set_title(
            f"V-graph XY projection | frame {frame_number + 1}/{len(frame_indices)} | "
            f"mode={frame.mode} | rejects={rejected_count}\n{status}"
        )

        xyz_path_line.set_data(path_so_far[:, 0], path_so_far[:, 1])
        xyz_path_line.set_3d_properties(path_z)
        xyz_robot_line.set_data([frame.pose[0]], [frame.pose[1]])
        xyz_robot_line.set_3d_properties(robot_z + 0.04)
        xyz_ax.set_title(f"XYZ path | theta={frame.pose[2]:.1f} deg")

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
        vgraph_segments_3d = snapshot_edge_segments_3d(snapshot)
        xytheta_vgraph_edges.set_segments(vgraph_segments_3d)
        xytheta_vgraph_edges._segments3d = vgraph_segments_3d
        route_state = snapshot_route_state(snapshot)
        if len(route_state):
            xytheta_vgraph_route.set_data(route_state[:, 0], route_state[:, 1])
            xytheta_vgraph_route.set_3d_properties(route_state[:, 2])
        else:
            xytheta_vgraph_route.set_data([], [])
            xytheta_vgraph_route.set_3d_properties([])
        set_3d_offsets(frontier_state_nodes, snapshot_state_offsets(snapshot, "frontier"))
        set_3d_offsets(contour_state_nodes, snapshot_state_offsets(snapshot, "terrain_contour"))
        set_3d_offsets(goal_state_nodes, snapshot_state_offsets(snapshot, "goal"))
        set_3d_offsets(selected_state_node, selected_state_offset(snapshot))
        xytheta_path_line.set_data(path_x, path_y)
        xytheta_path_line.set_3d_properties(path_theta)
        xytheta_robot_line.set_data([frame.pose[0]], [frame.pose[1]])
        xytheta_robot_line.set_3d_properties([frame.pose[2] % 360.0])
        xytheta_active_line.set_data(
            [frame.active_goal_xy[0], frame.active_goal_xy[0]],
            [frame.active_goal_xy[1], frame.active_goal_xy[1]],
        )
        xytheta_active_line.set_3d_properties([0.0, 360.0])
        xytheta_ax.set_title("X-Y-Theta V-graph and local knowledge")
        return (
            map_image,
            edge_collection,
            route_line,
            map_path_line,
            map_goal_line,
            frontier_nodes,
            contour_nodes,
            goal_nodes,
            selected_node,
            map_robot,
            sensor_circle,
            xyz_path_line,
            xyz_robot_line,
            known_scatter,
            frontier_scatter,
            xytheta_vgraph_edges,
            xytheta_vgraph_route,
            frontier_state_nodes,
            contour_state_nodes,
            goal_state_nodes,
            selected_state_node,
            xytheta_path_line,
            xytheta_robot_line,
            xytheta_active_line,
        )

    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval_ms, blit=False)
    gif_output.parent.mkdir(parents=True, exist_ok=True)
    fps = max(1, round(1000 / max(1, interval_ms)))
    animation.save(gif_output, writer=PillowWriter(fps=fps))

    if mp4_output is not None:
        import cv2

        mp4_output.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        writer = cv2.VideoWriter(
            str(mp4_output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            plt.close(fig)
            raise ValueError(f"Could not open MP4 writer for {mp4_output}.")
        for frame_number in range(len(frame_indices)):
            update(frame_number)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)
        writer.release()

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
    parser.add_argument("--plane-half-extent", type=float, default=DEFAULT_PLANE_HALF_EXTENT)
    parser.add_argument("--sensor-radius", type=float, default=DEFAULT_SENSOR_RADIUS)
    parser.add_argument("--goal-reach-radius", type=float, default=DEFAULT_GOAL_REACH_RADIUS)
    parser.add_argument("--execute-spatial-steps", type=int, default=DEFAULT_EXECUTE_SPATIAL_STEPS)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--frontier-candidates", type=int, default=DEFAULT_FRONTIER_CANDIDATES)
    parser.add_argument("--frontier-goal-weight", type=float, default=DEFAULT_FRONTIER_GOAL_WEIGHT)
    parser.add_argument("--planner", choices=("vgraph", "legacy-frontier"), default=DEFAULT_PLANNER)
    parser.add_argument("--vgraph-approx-epsilon", type=float, default=DEFAULT_VGRAPH_APPROX_EPSILON)
    parser.add_argument("--vgraph-min-node-separation-cells", type=int, default=DEFAULT_VGRAPH_MIN_NODE_SEPARATION_CELLS)
    parser.add_argument("--vgraph-max-edge-length", type=float, default=DEFAULT_VGRAPH_MAX_EDGE_LENGTH)
    parser.add_argument("--vehicle-min-turn-radius", type=float, default=DEFAULT_VEHICLE_MIN_TURN_RADIUS)
    parser.add_argument("--vehicle-edge-sample-step", type=float, default=DEFAULT_VEHICLE_EDGE_SAMPLE_STEP)
    parser.add_argument("--vehicle-edge-max-expansions", type=int, default=DEFAULT_VEHICLE_EDGE_MAX_EXPANSIONS)
    parser.add_argument(
        "--vehicle-forward-only",
        action="store_true",
        default=not DEFAULT_VEHICLE_ALLOW_REVERSE,
        help="Disable reverse car-like primitives in the V-graph edge detector.",
    )
    parser.add_argument("--xyz-output", type=Path, default=here / DEFAULT_XYZ_OUTPUT)
    parser.add_argument("--map-output", type=Path, default=here / DEFAULT_MAP_OUTPUT)
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--animation-output", type=Path, default=here / DEFAULT_ANIMATION_OUTPUT)
    parser.add_argument("--xytheta-animation-output", type=Path, default=here / DEFAULT_XYTHETA_ANIMATION_OUTPUT)
    parser.add_argument("--debug-video-output", type=Path, default=here / DEFAULT_DEBUG_VIDEO_OUTPUT)
    parser.add_argument("--debug-mp4-output", type=Path, default=here / DEFAULT_DEBUG_MP4_OUTPUT)
    parser.add_argument("--animation-stride", type=int, default=DEFAULT_ANIMATION_STRIDE)
    parser.add_argument("--animation-interval", type=int, default=DEFAULT_ANIMATION_INTERVAL_MS)
    parser.add_argument("--animation-max-frames", type=int, default=DEFAULT_ANIMATION_MAX_FRAMES)
    parser.add_argument("--xytheta-animation-theta-stride", type=int, default=DEFAULT_XYTHETA_ANIMATION_THETA_STRIDE)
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
    if args.goal_reach_radius <= 0:
        raise ValueError("--goal-reach-radius must be greater than 0.")
    if args.execute_spatial_steps <= 0:
        raise ValueError("--execute-spatial-steps must be greater than 0.")
    if args.animation_stride <= 0:
        raise ValueError("--animation-stride must be greater than 0.")
    if args.animation_interval <= 0:
        raise ValueError("--animation-interval must be greater than 0.")
    if args.xytheta_animation_theta_stride <= 0:
        raise ValueError("--xytheta-animation-theta-stride must be greater than 0.")
    if args.frontier_candidates <= 0:
        raise ValueError("--frontier-candidates must be greater than 0.")
    if args.vgraph_approx_epsilon <= 0:
        raise ValueError("--vgraph-approx-epsilon must be greater than 0.")
    if args.vgraph_min_node_separation_cells < 1:
        raise ValueError("--vgraph-min-node-separation-cells must be at least 1.")
    if args.vgraph_max_edge_length < 0:
        raise ValueError("--vgraph-max-edge-length must be greater than or equal to 0.")
    if args.vehicle_min_turn_radius <= 0:
        raise ValueError("--vehicle-min-turn-radius must be greater than 0.")
    if args.vehicle_edge_sample_step <= 0:
        raise ValueError("--vehicle-edge-sample-step must be greater than 0.")
    if args.vehicle_edge_max_expansions <= 0:
        raise ValueError("--vehicle-edge-max-expansions must be greater than 0.")

    cones = default_exploration_cones()
    result, arrays = run_exploration(
        cones,
        args.plane_half_extent,
        args.traversability_threshold,
        args.grid_size,
        args.theta_samples,
        tuple(args.start),
        tuple(args.goal),
        args.sensor_radius,
        args.goal_reach_radius,
        args.execute_spatial_steps,
        args.max_iterations,
        args.frontier_candidates,
        args.frontier_goal_weight,
        args.planner,
        args.vgraph_approx_epsilon,
        args.vgraph_min_node_separation_cells,
        args.vgraph_max_edge_length,
        args.vehicle_min_turn_radius,
        args.vehicle_edge_sample_step,
        args.vehicle_edge_max_expansions,
        not args.vehicle_forward_only,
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
        if args.planner == "vgraph":
            draw_vgraph_debug_animation(
                args.debug_video_output,
                args.debug_mp4_output,
                result,
                full_traversable,
                x_edges,
                y_edges,
                theta_edges,
                traversable_xy,
                cones,
                args.plane_half_extent,
                args.sensor_radius,
                tuple(args.start),
                tuple(args.goal),
                args.animation_stride,
                args.animation_interval,
                args.animation_max_frames,
                args.xytheta_animation_theta_stride,
            )

    print(f"Planner: {args.planner}")
    print(f"Exploration status: {result.status}")
    print(f"Reached goal: {result.reached_goal}")
    print(f"Iterations: {result.iterations}")
    print(f"Path points: {len(result.path)}")
    print(f"History frames: {len(result.frames)}")
    print(f"Known cells: {int(np.count_nonzero(result.known_xy))}/{result.known_xy.size}")
    print(f"Saved XYZ path image: {args.xyz_output}")
    print(f"Saved known/frontier map: {args.map_output}")
    if args.animate:
        print(f"Saved exploration animation: {args.animation_output}")
        print(f"Saved X-Y-Theta exploration animation: {args.xytheta_animation_output}")
        if args.planner == "vgraph":
            print(f"Saved V-graph debug animation: {args.debug_video_output}")
            print(f"Saved V-graph debug MP4: {args.debug_mp4_output}")


if __name__ == "__main__":
    main()
