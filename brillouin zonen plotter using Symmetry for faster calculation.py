import struct
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ---------------------------------------------------------
# 1. Reziproke Gittervektoren definieren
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
        return np.array([
            [-1.0,  1.0,  1.0],
            [ 1.0, -1.0,  1.0],
            [ 1.0,  1.0, -1.0],
        ])
    elif lattice == "bcc":
        return np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ])
    elif lattice in ("hex", "hcp"):
        ca = np.sqrt(8.0 / 3.0)
        return np.array([
            [1.0, 1.0 / np.sqrt(3.0), 0.0],
            [0.0, 2.0 / np.sqrt(3.0), 0.0],
            [0.0, 0.0, 1.0 / ca],
        ])
    else:
        raise ValueError(f"Unbekanntes Gitter '{lattice}'. Nutze: fcc, bcc, sc, hex")


def generate_reciprocal_vectors(basis: np.ndarray, max_index: int = 3) -> np.ndarray:
    rng = np.arange(-max_index, max_index + 1)
    h, k, l = np.meshgrid(rng, rng, rng, indexing="ij")
    hkl = np.stack([h.ravel(), k.ravel(), l.ravel()], axis=1)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    G = hkl @ basis
    return G[np.argsort(np.linalg.norm(G, axis=1))]


# ---------------------------------------------------------
# 2. Exaktes 3D-Polyeder-Splitting für Zonen 1..n
# ---------------------------------------------------------
def make_cube(half_size: float) -> list[np.ndarray]:
    L = half_size
    v = np.array([
        [-L, -L, -L], [ L, -L, -L], [ L,  L, -L], [-L,  L, -L],
        [-L, -L,  L], [ L, -L,  L], [ L,  L,  L], [-L,  L,  L],
    ])
    idx = [
        [0, 3, 2, 1], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [0, 4, 7, 3], [1, 2, 6, 5],
    ]
    return [v[f] for f in idx]


def deduplicate_points(pts: list[np.ndarray], tol: float = 1e-7) -> np.ndarray:
    unique = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < tol for q in unique):
            unique.append(p)
    return np.array(unique) if unique else np.empty((0, 3))


def clean_polygon(pts: list[np.ndarray], tol: float = 1e-7) -> np.ndarray | None:
    if len(pts) < 3:
        return None
    cleaned = []
    for p in pts:
        if not cleaned or np.linalg.norm(p - cleaned[-1]) > tol:
            cleaned.append(p)
    if len(cleaned) >= 2 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= tol:
        cleaned.pop()
    return np.array(cleaned) if len(cleaned) >= 3 else None


def split_polyhedron(faces: list[np.ndarray], normal: np.ndarray, d: float, eps: float = 1e-8):
    all_pts = np.vstack(faces)
    dists = all_pts @ normal - d

    if np.max(dists) <= eps:
        return faces, None
    if np.min(dists) >= -eps:
        return None, faces

    neg_faces, pos_faces, cap_pts = [], [], []

    for poly in faces:
        s = poly @ normal - d
        sides = np.where(s < -eps, -1, np.where(s > eps, 1, 0))
        neg_poly, pos_poly = [], []
        m = len(poly)

        for i in range(m):
            p1, s1, side1 = poly[i], s[i], sides[i]
            p2, s2, side2 = poly[(i + 1) % m], s[(i + 1) % m], sides[(i + 1) % m]

            if side1 <= 0:
                neg_poly.append(p1)
            if side1 >= 0:
                pos_poly.append(p1)
            if side1 == 0:
                cap_pts.append(p1)

            if (side1 < 0 and side2 > 0) or (side1 > 0 and side2 < 0):
                t = -s1 / (s2 - s1)
                pint = p1 + t * (p2 - p1)
                neg_poly.append(pint)
                pos_poly.append(pint)
                cap_pts.append(pint)

        np_clean = clean_polygon(neg_poly)
        pp_clean = clean_polygon(pos_poly)
        if np_clean is not None:
            neg_faces.append(np_clean)
        if pp_clean is not None:
            pos_faces.append(pp_clean)

    cap = deduplicate_points(cap_pts)
    if len(cap) >= 3:
        center = cap.mean(axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(normal, ref)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        angles = np.arctan2((cap - center) @ v, (cap - center) @ u)
        cap_ccw = cap[np.argsort(angles)]
        neg_faces.append(cap_ccw)
        pos_faces.append(cap_ccw[::-1])

    return (neg_faces if len(neg_faces) >= 4 else None,
            pos_faces if len(pos_faces) >= 4 else None)


def compute_n_brillouin_zones(lattice: str, n_zones: int, solid: bool = True) -> dict[int, list[np.ndarray]]:
    """
    Berechnet alle Brillouin-Zonen 1 bis n_zones in einem Durchlauf.
    Rückgabe: {1: faces_zone_1, 2: faces_zone_2, ..., n_zones: faces_zone_n}
    """
    basis = get_reciprocal_basis(lattice)
    max_idx = max(2, int(np.ceil(1.5 * (n_zones ** (1 / 3)))) + 1)
    G_all = generate_reciprocal_vectors(basis, max_index=max_idx)
    G_norms = np.linalg.norm(G_all, axis=1)

    box_size = float(np.max(np.linalg.norm(basis, axis=1)) * (1.2 + 0.7 * n_zones))
    cells = [(make_cube(box_size), 0)]

    for G, g_len in zip(G_all, G_norms):
        max_r = max(np.max(np.linalg.norm(np.vstack(c[0]), axis=1)) for c in cells)
        if 0.5 * g_len > max_r + 1e-6:
            break

        normal = G / g_len
        d = 0.5 * g_len
        next_cells = []

        for faces, count in cells:
            neg, pos = split_polyhedron(faces, normal, d)
            if neg is not None:
                next_cells.append((neg, count))
            if pos is not None and count + 1 < n_zones:
                next_cells.append((pos, count + 1))

        cells = next_cells

    G_half_sq = 0.5 * (G_norms ** 2)
    eps_probe = 1e-5
    zones = {}

    for k in range(1, n_zones + 1):
        selected = [faces for faces, c in cells if (c < k if solid else c == k - 1)]
        surface_faces = []

        for faces in selected:
            for poly in faces:
                n_vec = np.cross(poly[1] - poly[0], poly[2] - poly[0])
                norm = np.linalg.norm(n_vec)
                if norm < 1e-12:
                    continue
                n_vec /= norm

                probe = poly.mean(axis=0) + eps_probe * n_vec
                zone_idx = int(np.sum((G_all @ probe) > G_half_sq))

                if solid:
                    if zone_idx >= k:
                        surface_faces.append(poly)
                else:
                    if zone_idx != k - 1:
                        surface_faces.append(poly)

        zones[k] = surface_faces

    return zones


# ---------------------------------------------------------
# 3. STL-Export (einzeln + alle nebeneinander)
# ---------------------------------------------------------
def write_stl_file(faces: list[np.ndarray], filename: str, scale: float):
    triangles = []
    for poly in faces:
        p = poly * scale
        for i in range(1, len(p) - 1):
            v0, v1, v2 = p[0], p[i], p[i + 1]
            n = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(n)
            if norm > 1e-12:
                triangles.append((n / norm, v0, v1, v2))

    with open(filename, "wb") as f:
        header = f"Brillouin Zones STL ({len(triangles)} triangles)".encode("ascii")
        f.write(header.ljust(80, b"\x00")[:80])
        f.write(struct.pack("<I", len(triangles)))
        for n, v0, v1, v2 in triangles:
            f.write(struct.pack(
                "<12fH",
                n[0], n[1], n[2],
                v0[0], v0[1], v0[2],
                v1[0], v1[1], v1[2],
                v2[0], v2[1], v2[2],
                0
            ))
    print(f"Gespeichert: {filename} ({len(triangles)} Dreiecke)")


def export_all_zones_stl(zones: dict[int, list[np.ndarray]], lattice: str, suffix: str,
                         max_zone_mm: float = 50.0, combined_row: bool = True):
    """Exportiert jede Zone einzeln und optional alle n Zonen nebeneinander im selben Maßstab."""
    largest_pts = np.vstack(zones[max(zones.keys())])
    max_span = float(np.max(largest_pts.max(axis=0) - largest_pts.min(axis=0)))
    scale = max_zone_mm / max_span if max_span > 0 else 1.0

    combined_faces = []
    spacing = max_span * 1.25  # Abstand zwischen den Zonen in der Sammel-STL

    for idx, (k, faces) in enumerate(sorted(zones.items())):
        fname = f"bz_{lattice.lower()}_zone{k}_{suffix}.stl"
        write_stl_file(faces, fname, scale=scale)

        if combined_row:
            offset = np.array([idx * spacing, 0.0, 0.0])
            combined_faces.extend([poly + offset for poly in faces])

    if combined_row and len(zones) > 1:
        fname_all = f"bz_{lattice.lower()}_zones_1_to_{len(zones)}_{suffix}_all.stl"
        write_stl_file(combined_faces, fname_all, scale=scale)


# ---------------------------------------------------------
# 4. 3D-Plot für alle n Zonen (nebeneinander oder geschachtelt)
# ---------------------------------------------------------
def plot_n_zones_3d(zones: dict[int, list[np.ndarray]], lattice: str, layout: str = "grid"):
    """
    layout:
      "grid"   -> Jede Zone als eigenes 3D-Subplot nebeneinander
      "nested" -> Alle Zonen halbtransparent ineinander geschachtelt
    """
    n = len(zones)
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(n, 2)))
    max_range = max(
        np.max(np.abs(np.vstack(faces))) for faces in zones.values()
    ) * 1.1

    if layout == "nested":
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        for i, (k, faces) in enumerate(sorted(zones.items())):
            alpha = max(0.18, 0.85 - 0.18 * i)
            coll = Poly3DCollection(
                faces, facecolors=colors[i], edgecolors="#1B263B", linewidths=0.5, alpha=alpha
            )
            ax.add_collection3d(coll)

        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_box_aspect([1, 1, 1])
        ax.set_title(f"{lattice.upper()}: Brillouin-Zonen 1–{n} (geschachtelt)")
    else:
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        fig = plt.figure(figsize=(4.5 * cols, 4.2 * rows))

        for i, (k, faces) in enumerate(sorted(zones.items())):
            ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
            coll = Poly3DCollection(
                faces, facecolors=colors[i], edgecolors="#1B263B", linewidths=0.6, alpha=0.9
            )
            ax.add_collection3d(coll)
            ax.set_xlim(-max_range, max_range)
            ax.set_ylim(-max_range, max_range)
            ax.set_zlim(-max_range, max_range)
            ax.set_box_aspect([1, 1, 1])
            ax.set_title(f"Zone {k}")
            ax.set_xlabel("kx")
            ax.set_ylabel("ky")
            ax.set_zlabel("kz")

        fig.suptitle(f"{lattice.upper()}: Brillouin-Zonen 1 bis {n}", fontsize=13)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------
if __name__ == "__main__":
    lattice = input("Gittertyp (fcc, bcc, sc, hex) [fcc]: ").strip() or "fcc"
    n_zones = int(input("Wie viele Zonen (1 bis n)? [3]: ").strip() or "3")
    mode = input("Massiv als äußere Hülle (j) oder nur die jeweilige Schale (n)? [j]: ").strip().lower()
    solid = (mode != "n")
    layout = input("3D-Ansicht: nebeneinander (grid) oder ineinander (nested)? [grid]: ").strip().lower() or "grid"

    print(f"\nBerechne Zonen 1 bis {n_zones} für {lattice.upper()}...")
    zones = compute_n_brillouin_zones(lattice, n_zones, solid=solid)

    suffix = "solid" if solid else "shell"
    export_all_zones_stl(zones, lattice, suffix, max_zone_mm=50.0, combined_row=True)
    plot_n_zones_3d(zones, lattice, layout=layout)