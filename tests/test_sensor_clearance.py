"""Sensors must keep their stand-off from the FEM mesh that is solved, not only from the skin STL."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import Delaunay

from inob.sensors.triaxial import enforce_fem_clearance, fem_boundary_surface


def _ball_mesh(radius: float = 50.0, n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((n, 3))
    pts *= (radius * rng.random(n) ** (1 / 3) / np.linalg.norm(pts, axis=1))[:, None]
    shell = rng.standard_normal((400, 3))
    shell *= radius / np.linalg.norm(shell, axis=1)[:, None]
    nodes = np.vstack([pts, shell])
    return nodes, Delaunay(nodes).simplices


def test_boundary_surface_is_the_outer_shell():
    nodes, tets = _ball_mesh()
    surf = fem_boundary_surface(nodes, tets)
    radii = np.linalg.norm(surf.vertices[np.unique(surf.faces)], axis=1)
    # the convex hull of the cloud: every surface vertex is near the outer radius, none deep inside
    assert radii.min() > 40.0
    assert radii.max() <= 50.0 + 1e-9
    assert surf.is_watertight


def test_one_based_tets_give_the_same_surface():
    nodes, tets = _ball_mesh()
    a = fem_boundary_surface(nodes, tets)
    b = fem_boundary_surface(nodes, tets + 1)
    assert len(a.faces) == len(b.faces)


def test_sensors_inside_or_too_close_are_moved_out():
    nodes, tets = _ball_mesh()
    surf = fem_boundary_surface(nodes, tets)
    rng = np.random.default_rng(1)
    normals = rng.standard_normal((60, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # a third inside the conductor, a third 2 mm off it, a third already 30 mm clear
    r = np.r_[np.full(20, 45.0), np.full(20, 52.0), np.full(20, 80.0)]
    pos = normals * r[:, None]
    out, moved = enforce_fem_clearance(pos, normals, surf, 10.0)
    _, dist, _ = trimesh.proximity.closest_point(surf, out)
    assert not surf.contains(out).any()
    assert dist.min() >= 10.0 - 1e-6
    assert (moved[:40] > 0).all()
    assert np.allclose(moved[40:], 0.0)
    # moved along its own normal only
    assert np.allclose(np.cross(out - pos, normals), 0.0, atol=1e-9)
