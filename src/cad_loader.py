from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    CAD_DEFAULT_COLOR_BGR,
    CAD_DEFAULT_Z_CENTER_MM,
    CAD_MAX_FACES,
    CAD_MIN_GLASS_CLEARANCE_MM,
    SCENES_DIR,
    TABLE_Y,
)

SUPPORTED_CAD_EXTENSIONS = {".stl", ".obj"}

# Znormalizowany kierunek głównego źródła światła (prawy-górny-przód)
_LIGHT_DIR = np.array([0.35, 0.75, 0.55], dtype=np.float64)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)


@dataclass
class CadMesh:
    """Reprezentacja siatki trójkątów modelu CAD w skali fizycznej 1:1 (mm)."""

    name: str
    source_path: Path
    raw_vertices: np.ndarray          # (V, 3) float64 - surowe współrzędne z pliku CAD (mm)
    faces: np.ndarray                 # (F, 3) int32 - indeksy wierzchołków trójkątów
    base_colors_bgr: np.ndarray       # (F, 3) uint8 - bazowe kolory ścianek BGR
    source_face_count: int = 0
    z_up: bool = False
    yaw_steps: int = 0
    user_offset_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    vertices: np.ndarray = field(init=False)           # (V, 3) float64 po ułożeniu na stole
    normals: np.ndarray = field(init=False)            # (F, 3) float64 jednostkowe normalne
    centers: np.ndarray = field(init=False)            # (F, 3) float64 środki ciężkości ścianek
    shaded_colors_bgr: np.ndarray = field(init=False)  # (F, 3) uint8 kolory po cieniowaniu
    dims_mm: Tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        if self.source_face_count <= 0:
            self.source_face_count = int(len(self.faces))
        self.update_transform(z_up=self.z_up, yaw_steps=self.yaw_steps)

    def update_transform(
        self,
        z_up: bool = False,
        yaw_steps: int = 0,
        table_y: float = TABLE_Y,
        target_z_center: float = CAD_DEFAULT_Z_CENTER_MM,
        min_glass_clearance: float = CAD_MIN_GLASS_CLEARANCE_MM,
    ) -> None:
        """Ustawia model w skali 1:1 (mm) na blacie stołu i przelicza cieniowanie."""
        self.z_up = bool(z_up)
        self.yaw_steps = int(yaw_steps) % 4

        v = self.raw_vertices.astype(np.float64, copy=True)

        # Konwersja Z-up (częsta w CAD: +Z góra, +Y w głąb) -> Y-up (+Y góra, -Z w głąb okna)
        # obrót o -90 stopni wokół osi +X (det = +1, zachowuje orientację normalnych)
        if self.z_up:
            v = np.column_stack((v[:, 0], v[:, 2], -v[:, 1]))

        # Obrót wielokrotnością 90 stopni wokół pionowej osi +Y na stole (det = +1)
        for _ in range(self.yaw_steps):
            v = np.column_stack((v[:, 2], v[:, 1], -v[:, 0]))

        mins = v.min(axis=0)
        maxs = v.max(axis=0)
        dims = maxs - mins
        self.dims_mm = (float(dims[0]), float(dims[1]), float(dims[2]))

        # Pozycjonowanie 1:1 mm: X wycentrowane w 0, dół na TABLE_Y, Z za szybą ekranu
        tx = -0.5 * (mins[0] + maxs[0])
        ty = table_y - mins[1]
        tz = target_z_center - 0.5 * (mins[2] + maxs[2])

        max_allowed_z = -abs(min_glass_clearance)
        if maxs[2] + tz > max_allowed_z:
            tz = max_allowed_z - maxs[2]

        v += np.array([tx, ty, tz], dtype=np.float64)

        # Uwzględnij swobodne przesunięcie obiektu przez użytkownika (również przed ekran Z > 0)
        offset = np.asarray(self.user_offset_mm, dtype=np.float64).copy()
        self.user_offset_mm = offset
        v += offset
        self.vertices = v

        # Wektory normalne i środki trójkątów
        v0 = v[self.faces[:, 0]]
        v1 = v[self.faces[:, 1]]
        v2 = v[self.faces[:, 2]]

        cross = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross, axis=1, keepdims=True)
        self.normals = cross / np.maximum(norms, 1e-12)
        self.centers = (v0 + v1 + v2) * (1.0 / 3.0)

        # Cieniowanie Lamberta + ambient + lekkie rozjaśnienie górnych płaszczyzn
        ndotl = self.normals @ _LIGHT_DIR
        intensity = (
            0.32
            + 0.64 * np.maximum(0.0, ndotl)
            + 0.10 * np.maximum(0.0, -ndotl)
            + 0.04 * self.normals[:, 1]
        )
        intensity = np.clip(intensity, 0.22, 1.05)
        shaded = np.clip(self.base_colors_bgr.astype(np.float64) * intensity[:, None], 0.0, 255.0)
        self.shaded_colors_bgr = shaded.astype(np.uint8)

    def toggle_up_axis(self) -> None:
        """Przełącza interpretację osi pionowej modelu między Y-up a Z-up (skala 1:1 bez zmian)."""
        self.update_transform(z_up=not self.z_up, yaw_steps=self.yaw_steps)

    def rotate_yaw_90(self) -> None:
        """Obraca model o 90 stopni na blacie stołu wokół osi Y (skala 1:1 bez zmian)."""
        self.update_transform(z_up=self.z_up, yaw_steps=(self.yaw_steps + 1) % 4)

    def translate(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> None:
        """Przesuwa model swobodnie w przestrzeni 3D (w tym przed płaszczyznę ekranu Z > 0)."""
        delta = np.array([dx, dy, dz], dtype=np.float64)
        self.user_offset_mm = self.user_offset_mm + delta
        self.vertices = self.vertices + delta
        self.centers = self.centers + delta

    def reset_offset(self) -> None:
        """Przywraca domyślne położenie modelu wycentrowanego na blacie stołu."""
        self.user_offset_mm = np.zeros(3, dtype=np.float64)
        self.update_transform(z_up=self.z_up, yaw_steps=self.yaw_steps)


def _clean_and_limit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_bgr: np.ndarray,
    max_faces: int = CAD_MAX_FACES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Usuwa zdegenerowane trójkąty i opcjonalnie upraszcza bardzo gęste siatki CAD."""
    if len(faces) == 0 or len(vertices) == 0:
        raise ValueError("Plik modelu CAD nie zawiera żadnych trójkątów.")

    # Odrzucenie trójkątów o zerowym polu
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid = areas2 > 1e-9
    faces = faces[valid]
    colors_bgr = colors_bgr[valid]

    if len(faces) == 0:
        raise ValueError("Wszystkie trójkąty w pliku CAD są zdegenerowane (zerowe pole).")

    original_count = int(len(faces))
    if max_faces <= 0 or original_count <= max_faces:
        return vertices, faces, colors_bgr, original_count

    # Klastrowanie wierzchołków na siatce przestrzennej dla zachowania ~60 FPS na CPU
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    diag = float(np.linalg.norm(maxs - mins))
    if diag < 1e-6:
        return vertices, faces, colors_bgr, original_count

    ratio = np.sqrt(original_count / float(max_faces))
    cell_size = max(diag / 400.0, (diag / 180.0) * ratio)

    cur_verts, cur_faces, cur_cols = vertices, faces, colors_bgr
    for _ in range(6):
        grid = np.round((cur_verts - mins) / cell_size).astype(np.int64)
        _, inv = np.unique(grid, axis=0, return_inverse=True)
        n_clusters = int(inv.max()) + 1

        # Średnia pozycja wierzchołków w każdym klastrze
        counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
        new_verts = np.column_stack([
            np.bincount(inv, weights=cur_verts[:, axis], minlength=n_clusters) / counts
            for axis in range(3)
        ])

        # Zachowanie dokładnych zewnętrznych gabarytów 1:1 mm na skrajnych wierzchołkach
        for axis in range(3):
            new_verts[np.argmin(new_verts[:, axis]), axis] = mins[axis]
            new_verts[np.argmax(new_verts[:, axis]), axis] = maxs[axis]

        mapped_faces = inv[cur_faces]
        non_deg = (
            (mapped_faces[:, 0] != mapped_faces[:, 1])
            & (mapped_faces[:, 1] != mapped_faces[:, 2])
            & (mapped_faces[:, 2] != mapped_faces[:, 0])
        )
        new_faces = mapped_faces[non_deg].astype(np.int32)
        new_cols = cur_cols[non_deg]

        # Usunięcie zduplikowanych ścian powstałych po ściągnięciu wierzchołków
        if len(new_faces) > 0:
            sorted_f = np.sort(new_faces, axis=1)
            _, unique_f_idx = np.unique(sorted_f, axis=0, return_index=True)
            unique_f_idx.sort()
            new_faces = new_faces[unique_f_idx]
            new_cols = new_cols[unique_f_idx]

        # Sprawdzenie niezerowego pola po uproszczeniu
        if len(new_faces) > 0:
            nv0, nv1, nv2 = new_verts[new_faces[:, 0]], new_verts[new_faces[:, 1]], new_verts[new_faces[:, 2]]
            n_valid = np.linalg.norm(np.cross(nv1 - nv0, nv2 - nv0), axis=1) > 1e-9
            new_faces = new_faces[n_valid]
            new_cols = new_cols[n_valid]

        if len(new_faces) == 0:
            break

        cur_verts, cur_faces, cur_cols = new_verts, new_faces, new_cols
        if len(cur_faces) <= max_faces:
            break
        cell_size *= 1.45

    return cur_verts, cur_faces, cur_cols, original_count


def _is_binary_stl(data: bytes) -> bool:
    """Rozpoznaje binarny plik STL na podstawie nagłówka i rozmiaru pliku."""
    if len(data) < 84:
        return False
    n_tris = struct.unpack_from("<I", data, 80)[0]
    if n_tris == 0 or (84 + n_tris * 50) != len(data):
        return False
    # Rzadki przypadek: plik ASCII o idealnie pasującym rozmiarze
    head = data[:512].lower()
    if head.startswith(b"solid") and b"facet" in head and b"vertex" in head:
        return False
    return True


def load_stl(path: Path, max_faces: int = CAD_MAX_FACES) -> CadMesh:
    """Wczytuje model CAD z pliku STL (binarnego lub ASCII) w skali 1:1 (mm)."""
    data = path.read_bytes()
    if _is_binary_stl(data):
        n_tris = struct.unpack_from("<I", data, 80)[0]
        stl_dtype = np.dtype([
            ("normal", "<f4", (3,)),
            ("verts", "<f4", (3, 3)),
            ("attr", "<u2"),
        ])
        records = np.frombuffer(data, dtype=stl_dtype, offset=84, count=n_tris)
        tri_verts = records["verts"].astype(np.float64)
    else:
        text = data.decode("utf-8", errors="ignore")
        coords: List[List[float]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.lower().startswith("vertex"):
                parts = line.split()
                if len(parts) >= 4:
                    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if len(coords) < 3 or len(coords) % 3 != 0:
            raise ValueError(f"Nieprawidłowy lub pusty plik STL: {path}")
        tri_verts = np.array(coords, dtype=np.float64).reshape(-1, 3, 3)

    unique_verts, inv = np.unique(tri_verts.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    colors_bgr = np.tile(np.array(CAD_DEFAULT_COLOR_BGR, dtype=np.uint8), (len(faces), 1))

    verts_clean, faces_clean, cols_clean, orig_count = _clean_and_limit_mesh(
        unique_verts, faces, colors_bgr, max_faces=max_faces
    )
    if len(faces_clean) < orig_count:
        print(f"[CAD] Uproszczono gęstą siatkę '{path.name}': {orig_count} -> {len(faces_clean)} trójkątów.")

    return CadMesh(
        name=path.stem,
        source_path=path,
        raw_vertices=verts_clean,
        faces=faces_clean,
        base_colors_bgr=cols_clean,
        source_face_count=orig_count,
    )


def _parse_mtl(mtl_path: Path) -> Dict[str, Tuple[int, int, int]]:
    """Wczytuje kolory dyfuzyjne Kd z pliku .mtl i konwertuje je z RGB [0..1] na BGR [0..255]."""
    materials: Dict[str, Tuple[int, int, int]] = {}
    if not mtl_path.is_file():
        return materials

    current_mtl: Optional[str] = None
    for raw_line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("newmtl "):
            current_mtl = line[7:].strip()
        elif line.startswith("Kd ") and current_mtl is not None:
            parts = line.split()
            if len(parts) >= 4:
                r = int(np.clip(float(parts[1]) * 255.0, 0.0, 255.0))
                g = int(np.clip(float(parts[2]) * 255.0, 0.0, 255.0))
                b = int(np.clip(float(parts[3]) * 255.0, 0.0, 255.0))
                materials[current_mtl] = (b, g, r)
    return materials


def load_obj(path: Path, max_faces: int = CAD_MAX_FACES) -> CadMesh:
    """Wczytuje model CAD z pliku Wavefront OBJ (+ opcjonalny .mtl) w skali 1:1 (mm)."""
    verts_list: List[List[float]] = []
    faces_list: List[List[int]] = []
    face_cols_list: List[Tuple[int, int, int]] = []

    materials: Dict[str, Tuple[int, int, int]] = {}
    current_col: Tuple[int, int, int] = CAD_DEFAULT_COLOR_BGR

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("mtllib "):
            mtl_rel = line[7:].strip()
            materials.update(_parse_mtl(path.parent / mtl_rel))
        elif line.startswith("usemtl "):
            mat_name = line[7:].strip()
            current_col = materials.get(mat_name, CAD_DEFAULT_COLOR_BGR)
        elif line.startswith("f "):
            tokens = line.split()[1:]
            if len(tokens) < 3:
                continue
            poly_idx: List[int] = []
            n_verts = len(verts_list)
            for tok in tokens:
                v_str = tok.split("/")[0]
                if not v_str:
                    continue
                raw_idx = int(v_str)
                idx = (n_verts + raw_idx) if raw_idx < 0 else (raw_idx - 1)
                poly_idx.append(idx)

            # Triangulacja wachlarzowa (obsługuje trójkąty, czworokąty i wielokąty z CAD)
            for i in range(1, len(poly_idx) - 1):
                faces_list.append([poly_idx[0], poly_idx[i], poly_idx[i + 1]])
                face_cols_list.append(current_col)

    if not verts_list or not faces_list:
        raise ValueError(f"Plik OBJ nie zawiera poprawnej geometrii: {path}")

    vertices = np.array(verts_list, dtype=np.float64)
    faces = np.array(faces_list, dtype=np.int32)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"Indeksy ścian w pliku OBJ wykraczają poza listę wierzchołków: {path}")

    colors_bgr = np.array(face_cols_list, dtype=np.uint8)
    verts_clean, faces_clean, cols_clean, orig_count = _clean_and_limit_mesh(
        vertices, faces, colors_bgr, max_faces=max_faces
    )
    if len(faces_clean) < orig_count:
        print(f"[CAD] Uproszczono gęstą siatkę '{path.name}': {orig_count} -> {len(faces_clean)} trójkątów.")

    return CadMesh(
        name=path.stem,
        source_path=path,
        raw_vertices=verts_clean,
        faces=faces_clean,
        base_colors_bgr=cols_clean,
        source_face_count=orig_count,
    )


def load_cad_file(path: Path, max_faces: int = CAD_MAX_FACES) -> CadMesh:
    """Wczytuje plik modelu CAD na podstawie rozszerzenia (.stl lub .obj)."""
    ext = path.suffix.lower()
    if ext == ".stl":
        return load_stl(path, max_faces=max_faces)
    if ext == ".obj":
        return load_obj(path, max_faces=max_faces)
    raise ValueError(f"Nieobsługiwany format pliku '{path.suffix}'. Użyj .stl lub .obj.")


def discover_cad_scenes(
    scenes_dir: Path = SCENES_DIR,
    extra_scene_path: Optional[Path] = None,
    max_faces: int = CAD_MAX_FACES,
) -> Tuple[List[CadMesh], Optional[int]]:
    """Wyszukuje modele .stl i .obj w katalogu scenes/ oraz opcjonalnie ładuje plik z --scene.

    Zwraca krotkę (lista_siatek_cad, indeks_wybranej_siatki_lub_None).
    """
    meshes: List[CadMesh] = []
    loaded_paths: Dict[Path, int] = {}
    selected_mesh_idx: Optional[int] = None

    if scenes_dir.is_dir():
        candidate_files = sorted(
            p for p in scenes_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_CAD_EXTENSIONS
        )
        for file_path in candidate_files:
            resolved = file_path.resolve()
            try:
                mesh = load_cad_file(resolved, max_faces=max_faces)
                loaded_paths[resolved] = len(meshes)
                meshes.append(mesh)
                print(
                    f"[+] Załadowano scenę CAD: {file_path.name} "
                    f"({mesh.dims_mm[0]:.1f}x{mesh.dims_mm[1]:.1f}x{mesh.dims_mm[2]:.1f} mm, "
                    f"{len(mesh.faces)} trójkątów)"
                )
            except Exception as exc:
                print(f"[!] Pominięto plik '{file_path.name}': {exc}")

    if extra_scene_path is not None:
        resolved_extra = extra_scene_path.resolve()
        if resolved_extra in loaded_paths:
            selected_mesh_idx = loaded_paths[resolved_extra]
        else:
            mesh = load_cad_file(resolved_extra, max_faces=max_faces)
            selected_mesh_idx = len(meshes)
            meshes.append(mesh)
            print(
                f"[+] Załadowano scenę CAD (--scene): {extra_scene_path.name} "
                f"({mesh.dims_mm[0]:.1f}x{mesh.dims_mm[1]:.1f}x{mesh.dims_mm[2]:.1f} mm, "
                f"{len(mesh.faces)} trójkątów)"
            )

    return meshes, selected_mesh_idx
