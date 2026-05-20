#!/usr/bin/env python3
"""Interactive GPU-backed two-frustum X-Y-Theta traversability viewer."""

from __future__ import annotations

import argparse
from pathlib import Path

import vtk
from vtk.util.numpy_support import numpy_to_vtk

import generate_two_frustum_traversability as terrain


def make_volume_actor(
    state,
    x_edges,
    y_edges,
    theta_edges,
    theta_scale: float,
    traversable_opacity: float,
    untraversable_opacity: float,
) -> vtk.vtkVolume:
    image = vtk.vtkImageData()
    image.SetDimensions(state.shape)
    image.SetOrigin(
        0.5 * (x_edges[0] + x_edges[1]),
        0.5 * (y_edges[0] + y_edges[1]),
        0.5 * (theta_edges[0] + theta_edges[1]) * theta_scale,
    )
    image.SetSpacing(
        x_edges[1] - x_edges[0],
        y_edges[1] - y_edges[0],
        (theta_edges[1] - theta_edges[0]) * theta_scale,
    )

    scalars = numpy_to_vtk(
        state.ravel(order="F"),
        deep=True,
        array_type=vtk.VTK_UNSIGNED_CHAR,
    )
    scalars.SetName("traversability_state")
    image.GetPointData().SetScalars(scalars)

    mapper = vtk.vtkSmartVolumeMapper()
    mapper.SetInputData(image)
    mapper.SetRequestedRenderModeToGPU()

    color = vtk.vtkColorTransferFunction()
    color.AddRGBPoint(0.0, 1.0, 1.0, 1.0)
    color.AddRGBPoint(1.0, 0.38, 0.72, 0.47)
    color.AddRGBPoint(2.0, 0.95, 0.20, 0.16)

    scalar_opacity = vtk.vtkPiecewiseFunction()
    scalar_opacity.AddPoint(0.0, 0.0)
    scalar_opacity.AddPoint(1.0, traversable_opacity)
    scalar_opacity.AddPoint(2.0, untraversable_opacity)

    volume_property = vtk.vtkVolumeProperty()
    volume_property.SetColor(color)
    volume_property.SetScalarOpacity(scalar_opacity)
    volume_property.SetInterpolationTypeToNearest()
    volume_property.ShadeOff()

    volume = vtk.vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(volume_property)
    return volume


def make_path_actor(path_array, theta_scale: float, radius: float) -> tuple[vtk.vtkActor, vtk.vtkActor]:
    points = vtk.vtkPoints()
    for x, y, theta in path_array:
        points.InsertNextPoint(float(x), float(y), float(theta * theta_scale))

    polyline = vtk.vtkPolyLine()
    polyline.GetPointIds().SetNumberOfIds(len(path_array))
    for i in range(len(path_array)):
        polyline.GetPointIds().SetId(i, i)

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

    path_actor = vtk.vtkActor()
    path_actor.SetMapper(mapper)
    path_actor.GetProperty().SetColor(0.95, 0.05, 0.05)
    path_actor.GetProperty().SetSpecular(0.35)
    path_actor.GetProperty().SetSpecularPower(18.0)

    endpoint_points = vtk.vtkPoints()
    endpoint_points.InsertNextPoint(*points.GetPoint(0))
    endpoint_points.InsertNextPoint(*points.GetPoint(len(path_array) - 1))
    endpoint_polydata = vtk.vtkPolyData()
    endpoint_polydata.SetPoints(endpoint_points)

    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(radius * 2.4)
    sphere.SetPhiResolution(18)
    sphere.SetThetaResolution(18)

    glyph = vtk.vtkGlyph3D()
    glyph.SetInputData(endpoint_polydata)
    glyph.SetSourceConnection(sphere.GetOutputPort())

    endpoint_mapper = vtk.vtkPolyDataMapper()
    endpoint_mapper.SetInputConnection(glyph.GetOutputPort())

    endpoint_actor = vtk.vtkActor()
    endpoint_actor.SetMapper(endpoint_mapper)
    endpoint_actor.GetProperty().SetColor(0.95, 0.05, 0.05)
    return path_actor, endpoint_actor


def add_axes(renderer: vtk.vtkRenderer, plane_half_extent: float, theta_display_height: float) -> None:
    axes = vtk.vtkCubeAxesActor()
    axes.SetBounds(
        -plane_half_extent,
        plane_half_extent,
        -plane_half_extent,
        plane_half_extent,
        0.0,
        theta_display_height,
    )
    axes.SetXAxisRange(-plane_half_extent, plane_half_extent)
    axes.SetYAxisRange(-plane_half_extent, plane_half_extent)
    axes.SetZAxisRange(0.0, 360.0)
    axes.SetXTitle("X")
    axes.SetYTitle("Y")
    axes.SetZTitle("Theta (deg)")
    axes.SetCamera(renderer.GetActiveCamera())
    for index in range(3):
        axes.GetTitleTextProperty(index).SetColor(0.1, 0.1, 0.1)
        axes.GetLabelTextProperty(index).SetColor(0.1, 0.1, 0.1)
    renderer.AddActor(axes)


def build_cones_from_args(args: argparse.Namespace) -> tuple[terrain.ConeSpec, terrain.ConeSpec]:
    return (
        terrain.ConeSpec(
            tuple(args.left_center),
            args.left_base_radius,
            args.left_top_radius,
            args.left_height,
            args.left_base_blend,
            args.left_top_blend,
        ),
        terrain.ConeSpec(
            tuple(args.right_center),
            args.right_base_radius,
            args.right_top_radius,
            args.right_height,
            args.right_base_blend,
            args.right_top_blend,
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open a GPU-backed two-frustum X-Y-Theta viewer.")
    parser.add_argument("--left-center", type=float, nargs=2, default=terrain.DEFAULT_LEFT_CENTER)
    parser.add_argument("--right-center", type=float, nargs=2, default=terrain.DEFAULT_RIGHT_CENTER)
    parser.add_argument("--left-base-radius", type=float, default=terrain.DEFAULT_LEFT_BASE_RADIUS)
    parser.add_argument("--left-top-radius", type=float, default=terrain.DEFAULT_LEFT_TOP_RADIUS)
    parser.add_argument("--left-height", type=float, default=terrain.DEFAULT_LEFT_HEIGHT)
    parser.add_argument("--left-base-blend", type=float, default=terrain.DEFAULT_LEFT_BASE_BLEND)
    parser.add_argument("--left-top-blend", type=float, default=terrain.DEFAULT_LEFT_TOP_BLEND)
    parser.add_argument("--right-base-radius", type=float, default=terrain.DEFAULT_RIGHT_BASE_RADIUS)
    parser.add_argument("--right-top-radius", type=float, default=terrain.DEFAULT_RIGHT_TOP_RADIUS)
    parser.add_argument("--right-height", type=float, default=terrain.DEFAULT_RIGHT_HEIGHT)
    parser.add_argument("--right-base-blend", type=float, default=terrain.DEFAULT_RIGHT_BASE_BLEND)
    parser.add_argument("--right-top-blend", type=float, default=terrain.DEFAULT_RIGHT_TOP_BLEND)
    parser.add_argument("--plane-half-extent", type=float, default=terrain.DEFAULT_PLANE_HALF_EXTENT)
    parser.add_argument("--traversability-threshold", type=float, default=terrain.DEFAULT_TRAVERSABILITY_THRESHOLD)
    parser.add_argument("--xytheta-grid-size", type=int, default=56)
    parser.add_argument("--xytheta-theta-samples", type=int, default=96)
    parser.add_argument("--xytheta-alpha", type=float, default=0.08, help="Traversable volume opacity.")
    parser.add_argument("--traversable-alpha", type=float, default=None, help="Traversable volume opacity. Overrides --xytheta-alpha.")
    parser.add_argument("--untraversable-alpha", type=float, default=0.72)
    parser.add_argument("--theta-display-height", type=float, default=12.0)
    parser.add_argument("--xytheta-path-start", type=float, nargs=3, default=None)
    parser.add_argument("--xytheta-path-goal", type=float, nargs=3, default=None)
    parser.add_argument("--xytheta-heading-tolerance", type=float, default=terrain.DEFAULT_XYTHETA_HEADING_TOLERANCE)
    parser.add_argument("--path-radius", type=float, default=0.08)
    parser.add_argument("--no-path", action="store_true")
    parser.add_argument("--screenshot", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cones = build_cones_from_args(args)
    terrain.validate_scene(cones, args.plane_half_extent)

    traversable_alpha = args.xytheta_alpha if args.traversable_alpha is None else args.traversable_alpha
    if not 0.0 <= traversable_alpha <= 1.0:
        raise ValueError("--traversable-alpha/--xytheta-alpha must be in [0, 1].")
    if not 0.0 <= args.untraversable_alpha <= 1.0:
        raise ValueError("--untraversable-alpha must be in [0, 1].")

    traversable, state, x_edges, y_edges, theta_edges = terrain.make_xytheta_state(
        cones,
        args.plane_half_extent,
        args.traversability_threshold,
        args.xytheta_grid_size,
        args.xytheta_theta_samples,
    )
    theta_scale = args.theta_display_height / 360.0

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)

    volume = make_volume_actor(
        state,
        x_edges,
        y_edges,
        theta_edges,
        theta_scale,
        traversable_alpha,
        args.untraversable_alpha,
    )
    renderer.AddVolume(volume)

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
    if not args.no_path:
        path_array = terrain.find_path_array(
            traversable,
            x_edges,
            y_edges,
            theta_edges,
            path_start,
            path_goal,
            args.plane_half_extent,
            args.xytheta_heading_tolerance,
        )
        path_actor, endpoint_actor = make_path_actor(path_array, theta_scale, args.path_radius)
        renderer.AddActor(path_actor)
        renderer.AddActor(endpoint_actor)
        print(f"Path points: {len(path_array)}")

    render_window = vtk.vtkRenderWindow()
    render_window.SetWindowName("Two-Frustum X-Y-Theta Traversability Viewer")
    render_window.SetSize(1280, 960)
    render_window.AddRenderer(renderer)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    camera.Azimuth(-45)
    camera.Elevation(24)
    camera.Zoom(1.1)
    add_axes(renderer, args.plane_half_extent, args.theta_display_height)

    render_window.Render()
    if args.screenshot is not None:
        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(render_window)
        window_to_image.Update()

        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(args.screenshot))
        writer.SetInputConnection(window_to_image.GetOutputPort())
        writer.Write()
        print(f"Saved screenshot: {args.screenshot}")

    interactor.Initialize()
    interactor.Start()


if __name__ == "__main__":
    main()
