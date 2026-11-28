import os
import time
import struct
import itertools
import numpy as np


# ---------------------------------------------------------
# 1. Reziprokes Gitter & 48 kubische Symmetrieoperationen
# ---------------------------------------------------------
def get_reciprocal_basis(lattice: str) -> np.ndarray:
    lattice = lattice.lower().strip()
    if lattice == "sc":
        return np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
    elif lattice == "fcc":
        # Reales FCC -> reziprokes BCC
        return np.array([
            [-1.0,  1.0,  1.0],
            [ 1.0, -1.0,  1.0],
            [ 1.0,  1.0, -1.0],
        ])
    elif lattice == "bcc":
        # Reales BCC -> reziprokes FCC
        return np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ])
    else:
        raise ValueError(f"Für 48-fache Symmetrie nur kubische Gitter: fcc, bcc, sc (bekommen: {lattice})")


def get_cubic_symmetry_ops() -> list[tuple[np.ndarray, float]]:
    """Erzeugt alle 48 Symmetriematrizen der kubischen Punktgruppe O_h inkl. Determinante."""
    ops = []
    eye = np.eye(3)
    for perm in itertools.permutations((0, 1, 2)):
        P = eye[list(perm)]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = P * np.array(signs)[:, None]
            ops.append((M, float(np.linalg.det(M))))
    return ops


def generate_reciprocal_vectors(basis: np.ndarray, g_max: float) -> np.ndarray:
    """Erzeugt garantiert alle reziproken Gittervektoren mit 0 < |G| <= g_max."""
    b_inv = np.linalg.inv(basis)
    bounds = [int(np.ceil(g_max * np.linalg.norm(b_inv[:, i]))) + 1 for i in range(3)]
    ranges = [np.arange(-b, b + 1) for b in bounds]
    h, k, l = np.meshgrid(*ranges, indexing="ij")
    hkl = np.stack([h.ravel(), k.ravel(), l.ravel()], axis=1)
    hkl = hkl[np.any(hkl != 0, axis=1)]

    G = hkl @ basis
    norms = np.linalg.norm(G, axis=1)
    mask = norms <= g_max
    G = G[mask]
    norms = norms[mask]
    return G[np.argsort(norms)]


# ---------------------------------------------------------
# 2. 2D-Polygon-Clipping im 1/48-Keil (0 <= z <= y <= x)
# ---------------------------------------------------------
def clip_polygon_halfspace(poly: np.ndarray, normal: np.ndarray, d: float, eps: float = 1e-9) -> np.ndarray | None:
    """Behält den Teil des konvexen 3D-Polygons mit (p · normal <= d)."""
    s = poly @ normal - d
    if np.max(s) <= eps:
        return poly
    if np.min(s) >= -eps:
        return None

    out = []
    m = len(poly)
    for i in range(m):
        p1, s1 = poly[i], s[i]
        p2, s2 = poly[(i + 1) % m], s[(i + 1) % m]
        in1 = s1 <= eps
        in2 = s2 <= eps
        if in1:
            out.append(p1)
        if in1 != in2:
            t = -s1 / (s2 - s1)
            out.append(p1 + t * (p2 - p1))

    if len(out) < 3:
        return None
    return np.array(out)


def split_polygon_2d(poly: np.ndarray, g_vec: np.ndarray, d: float, eps: float):
    """Teilt ein konvexes 2D-Polygon (im 3D-Raum) an der Ebene (p · g_vec = d)."""
    s = poly @ g_vec - d
    if np.max(s) <= eps:
        return poly, None
    if np.min(s) >= -eps:
        return None, poly

    neg, pos = [], []
    m = len(poly)
    for i in range(m):
        p1, s1 = poly[i], s[i]
        p2, s2 = poly[(i + 1) % m], s[(i + 1) % m]
        side1 = -1 if s1 < -eps else (1 if s1 > eps else 0)
        side2 = -1 if s2 < -eps else (1 if s2 > eps else 0)

        if side1 <= 0:
            neg.append(p1)
        if side1 >= 0:
            pos.append(p1)
        if (side1 < 0 and side2 > 0) or (side1 > 0 and side2 < 0):
            t = -s1 / (s2 - s1)
            pint = p1 + t * (p2 - p1)
            neg.append(pint)
            pos.append(pint)

    neg_arr = np.array(neg) if len(neg) >= 3 else None
    pos_arr = np.array(pos) if len(pos) >= 3 else None
    return neg_arr, pos_arr


def initial_wedge_polygon(normal: np.ndarray, d: float, r_box: float) -> np.ndarray | None:
    """Erzeugt die Schnittfläche der Bragg-Ebene (k · normal = d) mit dem 1/48-Keil."""
    p0 = d * normal
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)  # u x v == +normal (CCW-Orientierung bleibt erhalten)

    S = 4.0 * r_box
    poly = np.array([
        p0 - S * u - S * v,
        p0 + S * u - S * v,
        p0 + S * u + S * v,
        p0 - S * u + S * v,
    ])

    # Gegen die 4 Begrenzungsebenen des irreduziblen Keils (0 <= z <= y <= x <= r_box) clippen
    wedge_planes = [
        (np.array([0.0, 0.0, -1.0]), 0.0),   # z >= 0
        (np.array([0.0, -1.0, 1.0]), 0.0),   # y >= z
        (np.array([-1.0, 1.0, 0.0]), 0.0),   # x >= y
        (np.array([1.0, 0.0, 0.0]), r_box),  # x <= r_box
    ]
    for w_n, w_d in wedge_planes:
        poly = clip_polygon_halfspace(poly, w_n, w_d)
        if poly is None:
            return None

    # Fläche prüfen (entartete Kanten/Punkte verwerfen)
    area2 = 0.0
    for i in range(1, len(poly) - 1):
        area2 += np.linalg.norm(np.cross(poly[i] - poly[0], poly[i + 1] - poly[0]))
    if area2 < 1e-10:
        return None
    return poly


# ---------------------------------------------------------
# 3. Berechnung aller n Brillouin-Zonen im 1/48-Keil
# ---------------------------------------------------------
def compute_n_zones_wedge(lattice: str, n_zones: int) -> dict[int, list[np.ndarray]]:
    """
    Liefert für jede Zone k = 1..n_zones die äußeren Grenzflächen im 1/48-Keil.
    Rückgabe: {k: [poly1, poly2, ...]} (Normalen zeigen nach außen).
    """
    basis = get_reciprocal_basis(lattice)
    v_bz = abs(float(np.linalg.det(basis)))
    r_eq = ((3.0 * n_zones * v_bz) / (4.0 * np.pi)) ** (1.0 / 3.0)
    min_g = float(np.min(np.linalg.norm(basis, axis=1)))
    r_box = r_eq + 0.85 * min_g

    G_all = generate_reciprocal_vectors(basis, g_max=2.0 * r_box)
    G_norms = np.linalg.norm(G_all, axis=1)
    G_half_sq = 0.5 * (G_norms ** 2)
    n_planes = len(G_all)

    zone_faces: dict[int, list[np.ndarray]] = {k: [] for k in range(1, n_zones + 1)}

    for i in range(n_planes):
        g_len = G_norms[i]
        # Ebene kann nur im Keil liegen, wenn ihr Abstand <= sqrt(3)*r_box
        if 0.5 * g_len > np.sqrt(3.0) * r_box:
            break

        normal_i = G_all[i] / g_len
        poly0 = initial_wedge_polygon(normal_i, 0.5 * g_len, r_box)
        if poly0 is None:
            continue

        # Vektorisierter Bounding-Sphere-Vorfilter gegen alle anderen Bragg-Ebenen
        center = poly0.mean(axis=0)
        radius = float(np.max(np.linalg.norm(poly0 - center, axis=1)))
        dots = G_all @ center
        margin = radius * G_norms

        always_pos = (dots - margin) > (G_half_sq + 1e-7)
        always_pos[i] = False
        base_count = int(np.sum(always_pos))
        if base_count >= n_zones:
            continue  # Komplette Ebene liegt außerhalb von Zone n

        maybe_split = (~always_pos) & ((dots + margin) > (G_half_sq - 1e-7))
        maybe_split[i] = False
        cand_indices = np.nonzero(maybe_split)[0]

        polys = [(poly0, base_count)]
        for j in cand_indices:
            if not polys:
                break
            g_j = G_all[j]
            d_j = G_half_sq[j]
            eps_j = 1e-9 * G_norms[j]

            next_polys = []
            for p, c in polys:
                neg, pos = split_polygon_2d(p, g_j, d_j, eps_j)
                if neg is not None:
                    next_polys.append((neg, c))
                if pos is not None and c + 1 < n_zones:
                    next_polys.append((pos, c + 1))
            polys = next_polys

        # Sub-Polygone mit count == c bilden exakt die Außenfläche von Zone (c + 1)
        for p, c in polys:
            if 0 <= c < n_zones:
                zone_faces[c + 1].append(p)

    return zone_faces


# ---------------------------------------------------------
# 4. Vektorisierte 48-fache Spiegelung & schneller STL-Export
# ---------------------------------------------------------
def triangulate_polygons(faces: list[np.ndarray], flip: bool = False) -> np.ndarray:
    """Trianguliert konvexe Polygone als Array der Form (T, 3, 3)."""
    tris = []
    for p in faces:
        pts = p[::-1] if flip else p
        v0 = pts[0]
        for i in range(1, len(pts) - 1):
            tris.append((v0, pts[i], pts[i + 1]))
    return np.array(tris, dtype=np.float64) if tris else np.empty((0, 3, 3), dtype=np.float64)


def write_binary_stl_fast(tris: np.ndarray, filename: str, scale: float):
    """Schreibt (T, 3, 3)-Dreiecke vektorisiert in eine binäre STL-Datei."""
    if len(tris) == 0:
        return
    t = tris * scale
    v0, v1, v2 = t[:, 0], t[:, 1], t[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-12

    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    normals = normals[valid] / norms[valid, None]
    n_tris = len(v0)

    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    data = np.empty(n_tris, dtype=stl_dtype)
    data["normal"] = normals
    data["v0"] = v0
    data["v1"] = v1
    data["v2"] = v2
    data["attr"] = 0

    with open(filename, "wb") as f:
        header = f"Brillouin Zone STL ({n_tris} tris)".encode("ascii")
        f.write(header.ljust(80, b"\x00")[:80])
        f.write(struct.pack("<I", n_tris))
        f.write(data.tobytes())


def export_all_zones(zone_faces: dict[int, list[np.ndarray]], lattice: str,
                     solid: bool = True, max_zone_mm: float = 50.0):
    sym_ops = get_cubic_symmetry_ops()
    n_zones = max(zone_faces.keys())
    suffix = "solid" if solid else "shell"
    out_dir = f"bz_{lattice.lower()}_1_to_{n_zones}_{suffix}"
    os.makedirs(out_dir, exist_ok=True)

    # Einheitlicher Maßstab bezogen auf die größte Zone (Zone n)
    largest_pts = np.vstack(zone_faces[n_zones])
    max_coord = float(np.max(np.abs(largest_pts)))
    scale = max_zone_mm / (2.0 * max_coord) if max_coord > 0 else 1.0

    for k in range(1, n_zones + 1):
        # Außenfläche von Zone k
        tris_list = [triangulate_polygons(zone_faces[k], flip=False)]
        # Bei reiner Schale (solid=False) zusätzlich die Innenfläche (= umgedrehte Außenfläche von Zone k-1)
        if not solid and k > 1:
            tris_list.append(triangulate_polygons(zone_faces[k - 1], flip=True))

        wedge_tris = np.vstack([t for t in tris_list if len(t) > 0])

        # Alle 48 Symmetrieoperationen anwenden
        full_parts = []
        for M, det in sym_ops:
            t_sym = wedge_tris @ M.T
            if det < 0:
                t_sym = t_sym[:, [0, 2, 1], :]  # Winding-Order korrigieren
            full_parts.append(t_sym)
        full_tris = np.vstack(full_parts)

        fname = os.path.join(out_dir, f"bz_{lattice.lower()}_zone{k:02d}_{suffix}.stl")
        write_binary_stl_fast(full_tris, fname, scale=scale)
        print(f"  Zone {k:2d}: {len(full_tris):7d} Dreiecke -> {fname}")


# ---------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------
if __name__ == "__main__":
    lattice = input("Gittertyp (fcc, bcc, sc) [fcc]: ").strip().lower() or "fcc"
    n_zones = int(input("Anzahl Zonen (z. B. 30) [30]: ").strip() or "30")
    mode = input("Massiv als äußere Hülle (j) oder reine n-te Schale (n)? [j]: ").strip().lower()
    solid = (mode != "n")

    t0 = time.perf_counter()
    print(f"\nBerechne Zonen 1 bis {n_zones} für {lattice.upper()} im 1/48-Keil...")
    zone_faces = compute_n_zones_wedge(lattice, n_zones)
    t1 = time.perf_counter()
    print(f"Geometrie berechnet in {t1 - t0:.2f} s. Exportiere STLs...")

    export_all_zones(zone_faces, lattice, solid=solid, max_zone_mm=50.0)
    t2 = time.perf_counter()
    print(f"\nFertig! Gesamtzeit: {t2 - t0:.2f} s (Export: {t2 - t1:.2f} s)")