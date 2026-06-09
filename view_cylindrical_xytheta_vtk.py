#!/usr/bin/env python3
"""Interactive VTK viewer for cylindrical X/Y-as-radius exploration views."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import vtk

import explore_cylindrical_xytheta_planning as cylindrical
import generate_two_frustum_traversability as terrain


def make_points_actor(
    points_array: np.ndarray,
    color: tuple[float, float, float],
    point_size: float,
    opacity: float,
) -> vtk.vtkActor:
    points = vtk.vtkPoints()
    for x, y, z in points_array:
        points.InsertNextPoint(float(x), float(y), float(z))

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)

    glyph = vtk.vtkVertexGlyphFilter()
    glyph.SetInputData(polydata)
    glyph.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetPointSize(point_size)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def make_polyline_actor(
    points_array: np.ndarray,
    radius: float,
    color: tuple[float, float, float],
    opacity: float = 1.0,
) -> vtk.vtkActor:
    points = vtk.vtkPoints()
    for x, y, z in points_array:
        points.InsertNextPoint(float(x), float(y), float(z))

    polyline = vtk.vtkPolyLine()
    polyline.GetPointIds().SetNumberOfIds(len(points_array))
    for index in range(len(points_array)):
        polyline.GetPointIds().SetId(index, index)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polyline)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetLines(cells)

    tube = vtk.vtkTubeFilter()
    tube.SetInputData(polydata)
    tube.SetRadius(radius)
    tube.SetNumberOfSides(18)
    tube.CappingOn()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetSpecular(0.25)
    actor.GetProperty().SetSpecularPower(16.0)
    return actor


def make_sphere_actor(
    point: tuple[float, float, float],
    radius: float,
    color: tuple[float, float, float],
) -> vtk.vtkActor:
    source = vtk.vtkSphereSource()
    source.SetCenter(float(point[0]), float(point[1]), float(point[2]))
    source.SetRadius(radius)
    source.SetPhiResolution(24)
    source.SetThetaResolution(24)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetSpecular(0.25)
    actor.GetProperty().SetSpecularPower(16.0)
    return actor


def make_text_actor(text: str) -> vtk.vtkTextActor:
    actor = vtk.vtkTextActor()
    actor.SetInput(text)
    actor.GetTextProperty().SetFontSize(22)
    actor.GetTextProperty().SetColor(0.08, 0.08, 0.08)
    actor.GetTextProperty().BoldOn()
    actor.SetDisplayPosition(22, 22)
    return actor


def add_axes(
    renderer: vtk.vtkRenderer,
    radius_limit: float,
    height_edges: np.ndarray,
    height_label: str,
) -> None:
    axes = vtk.vtkCubeAxesActor()
    axes.SetBounds(
        -radius_limit,
        radius_limit,
        -radius_limit,
        radius_limit,
        float(height_edges[0]),
        float(height_edges[-1]),
    )
    axes.SetXTitle("r cos(theta)")
    axes.SetYTitle("r sin(theta)")
    axes.SetZTitle(height_label)
    axes.SetCamera(renderer.GetActiveCamera())
    for index in range(3):
        axes.GetTitleTextProperty(index).SetColor(0.1, 0.1, 0.1)
        axes.GetLabelTextProperty(index).SetColor(0.1, 0.1, 0.1)
    renderer.AddActor(axes)


def frame_from_index(result: cylindrical.ExplorationResult, frame_index: int) -> cylindrical.ExplorationFrame:
    index = frame_index
    if index < 0:
        index = len(result.frames) + index
    if not 0 <= index < len(result.frames):
        raise ValueError(f"--frame-index must be in [{-len(result.frames)}, {len(result.frames) - 1}].")
    return result.frames[index]


def cylindrical_points_for_axis(
    result: cylindrical.ExplorationResult,
    frame: cylindrical.ExplorationFrame,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    radius_axis: str,
    base_radius: float,
    goal_xy: tuple[float, float],
    theta_stride: int,
) -> dict[str, np.ndarray]:
    x_centers = cylindrical.centers(x_edges)
    y_centers = cylindrical.centers(y_edges)
    theta_centers = cylindrical.centers(theta_edges)
    theta_indices = np.arange(0, len(theta_centers), max(1, theta_stride), dtype=int)
    if theta_indices[-1] != len(theta_centers) - 1:
        theta_indices = np.append(theta_indices, len(theta_centers) - 1)

    radius_offset = cylindrical.cylindrical_radius_offset(base_radius)
    known = np.column_stack(
        cylindrical.cylindrical_known_points(
            frame,
            full_traversable,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
            radius_axis,
            radius_offset,
        )
    )
    frontier = np.column_stack(
        cylindrical.cylindrical_column_points(
            frame.frontier_xy,
            x_centers,
            y_centers,
            theta_centers,
            theta_indices,
            radius_axis,
            radius_offset,
        )
    )
    path = np.column_stack(
        cylindrical.cylindrical_path_points(
            result.path[: frame.path_index + 1],
            radius_axis,
            radius_offset,
        )
    )
    robot = np.column_stack(
        cylindrical.cylindrical_path_points(frame.pose[None, :], radius_axis, radius_offset)
    )
    start = np.column_stack(
        cylindrical.cylindrical_path_points(result.path[:1], radius_axis, radius_offset)
    )

    ring_theta = np.linspace(0.0, 360.0, 181)
    goal = np.column_stack(
        cylindrical.cylindrical_xy_ring(
            goal_xy,
            ring_theta,
            radius_axis,
            radius_offset,
        )
    )
    active = np.column_stack(
        cylindrical.cylindrical_xy_ring(
            frame.active_goal_xy,
            ring_theta,
            radius_axis,
            radius_offset,
        )
    )
    return {
        "known": known,
        "frontier": frontier,
        "path": path,
        "robot": robot,
        "start": start,
        "goal": goal,
        "active": active,
    }


def add_cylindrical_scene(
    renderer: vtk.vtkRenderer,
    result: cylindrical.ExplorationResult,
    frame: cylindrical.ExplorationFrame,
    full_traversable: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    theta_edges: np.ndarray,
    radius_axis: str,
    base_radius: float,
    goal_xy: tuple[float, float],
    theta_stride: int,
    point_size: float,
    path_radius: float,
) -> None:
    points = cylindrical_points_for_axis(
        result,
        frame,
        full_traversable,
        x_edges,
        y_edges,
        theta_edges,
        radius_axis,
        base_radius,
        goal_xy,
        theta_stride,
    )
    radius_edges = x_edges if radius_axis == "x" else y_edges
    height_edges = y_edges if radius_axis == "x" else x_edges
    radius_limit = cylindrical.cylindrical_radius_limit(radius_edges, base_radius)
    radius_label, height_label = cylindrical.cylindrical_labels(radius_axis)

    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(make_points_actor(points["known"], (0.38, 0.72, 0.47), point_size, 0.34))
    renderer.AddActor(make_points_actor(points["frontier"], (0.95, 0.76, 0.18), point_size * 1.35, 0.72))
    renderer.AddActor(make_polyline_actor(points["path"], path_radius, (0.05, 0.35, 0.85), 1.0))
    renderer.AddActor(make_polyline_actor(points["active"], path_radius * 0.62, (0.95, 0.48, 0.08), 0.9))
    renderer.AddActor(make_polyline_actor(points["goal"], path_radius * 0.72, (0.02, 0.02, 0.02), 1.0))
    renderer.AddActor(make_sphere_actor(tuple(points["robot"][0]), path_radius * 3.0, (0.95, 0.48, 0.08)))
    renderer.AddActor(make_sphere_actor(tuple(points["start"][0]), path_radius * 2.4, (0.04, 0.18, 0.42)))
    renderer.AddActor2D(
        make_text_actor(
            f"{radius_label}, R0={base_radius:g} | "
            f"frame={frame.path_index}/{len(result.path) - 1} | {result.status}"
        )
    )

    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    camera.Azimuth(-42)
    camera.Elevation(28)
    camera.Zoom(1.18)
    add_axes(renderer, radius_limit, height_edges, height_label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open latest cylindrical exploration views in VTK.")
    parser.add_argument("--radius-axis", choices=("x", "y", "both"), default="both")
    parser.add_argument("--cylindrical-base-radius", type=float, default=cylindrical.DEFAULT_CYLINDRICAL_BASE_RADIUS)
    parser.add_argument("--theta-stride", type=int, default=cylindrical.DEFAULT_CYLINDRICAL_ANIMATION_THETA_STRIDE)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--grid-size", type=int, default=terrain.DEFAULT_XYTHETA_GRID_SIZE)
    parser.add_argument("--theta-samples", type=int, default=terrain.DEFAULT_XYTHETA_THETA_SAMPLES)
    parser.add_argument("--traversability-threshold", type=float, default=terrain.DEFAULT_TRAVERSABILITY_THRESHOLD)
    parser.add_argument("--plane-half-extent", type=float, default=terrain.DEFAULT_PLANE_HALF_EXTENT)
    parser.add_argument("--sensor-radius", type=float, default=cylindrical.DEFAULT_SENSOR_RADIUS)
    parser.add_argument("--execute-spatial-steps", type=int, default=cylindrical.DEFAULT_EXECUTE_SPATIAL_STEPS)
    parser.add_argument("--max-iterations", type=int, default=cylindrical.DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--frontier-candidates", type=int, default=cylindrical.DEFAULT_FRONTIER_CANDIDATES)
    parser.add_argument("--frontier-goal-weight", type=float, default=cylindrical.DEFAULT_FRONTIER_GOAL_WEIGHT)
    parser.add_argument("--start", type=float, nargs=3, default=cylindrical.DEFAULT_START)
    parser.add_argument("--goal", type=float, nargs="+", default=cylindrical.DEFAULT_GOAL)
    parser.add_argument("--point-size", type=float, default=4.0)
    parser.add_argument("--path-radius", type=float, default=0.16)
    parser.add_argument("--window-width", type=int, default=1600)
    parser.add_argument("--window-height", type=int, default=920)
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--no-interact", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.goal) not in (2, 3):
        raise ValueError("--goal expects X Y, or X Y Z. Z is accepted but planning uses X Y.")
    if args.cylindrical_base_radius <= args.plane_half_extent:
        raise ValueError("--cylindrical-base-radius must be larger than --plane-half-extent.")
    if args.theta_stride <= 0:
        raise ValueError("--theta-stride must be greater than 0.")
    if args.point_size <= 0:
        raise ValueError("--point-size must be greater than 0.")
    if args.path_radius <= 0:
        raise ValueError("--path-radius must be greater than 0.")

    result, arrays = cylindrical.run_exploration(
        terrain.default_cones(),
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
    full_traversable, x_edges, y_edges, theta_edges, _ = arrays
    frame = frame_from_index(result, args.frame_index)

    render_window = vtk.vtkRenderWindow()
    render_window.SetWindowName("Cylindrical X-Y-Theta Exploration Viewer")
    render_window.SetSize(args.window_width, args.window_height)

    axes = ("x", "y") if args.radius_axis == "both" else (args.radius_axis,)
    for index, radius_axis in enumerate(axes):
        renderer = vtk.vtkRenderer()
        if len(axes) == 2:
            renderer.SetViewport(0.0 if index == 0 else 0.5, 0.0, 0.5 if index == 0 else 1.0, 1.0)
        render_window.AddRenderer(renderer)
        add_cylindrical_scene(
            renderer,
            result,
            frame,
            full_traversable,
            x_edges,
            y_edges,
            theta_edges,
            radius_axis,
            args.cylindrical_base_radius,
            (float(args.goal[0]), float(args.goal[1])),
            args.theta_stride,
            args.point_size,
            args.path_radius,
        )

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    interactor.Initialize()
    render_window.Render()

    print(
        "Cylindrical exploration: "
        f"status={result.status}, path_points={len(result.path)}, "
        f"known_cells={int(np.count_nonzero(result.known_xy))}/{result.known_xy.size}, "
        f"R0={args.cylindrical_base_radius:g}",
        flush=True,
    )

    if args.screenshot is not None:
        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(render_window)
        window_to_image.Update()

        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(args.screenshot))
        writer.SetInputConnection(window_to_image.GetOutputPort())
        writer.Write()
        print(f"Saved screenshot: {args.screenshot}", flush=True)

    if not args.no_interact:
        interactor.Start()


if __name__ == "__main__":
    main()
