import time
from typing import List, Optional
import cv2
import numpy as np

from src.cad_loader import CadMesh
from src.config import (
    COLOR_BLACK,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_ORANGE,
    COLOR_RED,
    COLOR_WHITE,
    COLOR_YELLOW,
    CUBE_CENTER_POS,
    CUBE_LEFT_POS,
    CUBE_RIGHT_POS,
    NEAR_PLANE_CLEARANCE_MM,
    ROOM_BACK_Z,
    RUBIK_SIZE,
    SCREEN_HEIGHT_MM,
    SCREEN_WIDTH_MM,
    TABLE_DEPTH_MM,
    TABLE_Y,
    WIN_H,
    WIN_W,
)


def build_rubik_mesh(center_pos: np.ndarray, size: float = RUBIK_SIZE) -> List[dict]:
    """Tworzy geometrię kostki Rubika z podziałem 3x3 naklejek na każdej ściance.

    Zwraca listę 6 ścian bazowych, z których każda zawiera 9 naklejek (sub-faces).
    """
    cx, cy, cz = center_pos
    hs = size / 2.0

    face_configs = [
        # Przód (+Z)
        (np.array([cx - hs, cy - hs, cz + hs]), np.array([size, 0, 0]), np.array([0, size, 0]), np.array([0, 0, 1.0]), COLOR_BLUE),
        # Tył (-Z)
        (np.array([cx + hs, cy - hs, cz - hs]), np.array([-size, 0, 0]), np.array([0, size, 0]), np.array([0, 0, -1.0]), COLOR_GREEN),
        # Prawa (+X)
        (np.array([cx + hs, cy - hs, cz + hs]), np.array([0, 0, -size]), np.array([0, size, 0]), np.array([1.0, 0, 0]), COLOR_RED),
        # Lewa (-X)
        (np.array([cx - hs, cy - hs, cz - hs]), np.array([0, 0, size]), np.array([0, size, 0]), np.array([-1.0, 0, 0]), COLOR_ORANGE),
        # Góra (+Y)
        (np.array([cx - hs, cy + hs, cz + hs]), np.array([size, 0, 0]), np.array([0, 0, -size]), np.array([0, 1.0, 0]), COLOR_YELLOW),
        # Dół (-Y)
        (np.array([cx - hs, cy - hs, cz - hs]), np.array([size, 0, 0]), np.array([0, 0, size]), np.array([0, -1.0, 0]), COLOR_WHITE),
    ]

    elements = []
    gap_ratio = 0.10  # Czarna fuga między naklejkami (10%)

    for origin, u_vec, v_vec, normal, sticker_col in face_configs:
        base_quad = np.array([
            origin,
            origin + u_vec,
            origin + u_vec + v_vec,
            origin + v_vec,
        ])
        center_face = origin + 0.5 * u_vec + 0.5 * v_vec

        u_step = u_vec / 3.0
        v_step = v_vec / 3.0
        gap_u = u_step * gap_ratio
        gap_v = v_step * gap_ratio

        stickers = []
        for i in range(3):
            for j in range(3):
                p0 = origin + i * u_step + j * v_step + gap_u * 0.5 + gap_v * 0.5
                p1 = p0 + u_step * (1.0 - gap_ratio)
                p2 = p1 + v_step * (1.0 - gap_ratio)
                p3 = p0 + v_step * (1.0 - gap_ratio)
                stickers.append(np.array([p0, p1, p2, p3]))

        elements.append({
            'normal': normal,
            'center': center_face,
            'base_quad': base_quad,
            'stickers': stickers,
            'stickers_arr': np.array(stickers, dtype=np.float64),
            'sticker_col': sticker_col,
        })

    return elements


def project_off_axis(
    points_3d: np.ndarray,
    eye_pos: np.ndarray,
    win_w: int = WIN_W,
    win_h: int = WIN_H,
    screen_w_mm: float = SCREEN_WIDTH_MM,
    screen_h_mm: float = SCREEN_HEIGHT_MM,
) -> np.ndarray:
    """Rzutowanie perspektywiczne off-axis (przecięcie promienia oko -> punkt ze szklaną szybą Z = 0)."""
    xe, ye, ze = eye_pos
    ze = max(float(ze), 80.0)

    denominator = (ze - points_3d[:, 2])
    denominator = np.where(np.abs(denominator) < 1e-4, 1e-4, denominator)
    t = ze / denominator

    x_scr = xe + t * (points_3d[:, 0] - xe)
    y_scr = ye + t * (points_3d[:, 1] - ye)

    hw = screen_w_mm / 2.0
    hh = screen_h_mm / 2.0

    u = ((x_scr + hw) / screen_w_mm) * win_w
    v = ((hh - y_scr) / screen_h_mm) * win_h

    return np.column_stack((np.clip(u, -1e6, 1e6), np.clip(v, -1e6, 1e6))).astype(np.int32)


class VirtualWindowRenderer:
    """Silnik rzutowania off-axis obsługujący scenę kostek Rubika oraz modele CAD (1:1 mm)."""

    def __init__(
        self,
        win_w: int = WIN_W,
        win_h: int = WIN_H,
        screen_w_mm: float = SCREEN_WIDTH_MM,
        screen_h_mm: float = SCREEN_HEIGHT_MM,
        cad_meshes: Optional[List[CadMesh]] = None,
        initial_scene_idx: int = 0,
    ):
        self.win_w = win_w
        self.win_h = win_h
        self.screen_w_mm = screen_w_mm
        self.screen_h_mm = screen_h_mm
        self.hw = screen_w_mm / 2.0
        self.hh = screen_h_mm / 2.0

        # Scena 0: 3 kostki Rubika; Sceny 1..N: modele CAD z katalogu scenes/
        self.cad_meshes: List[CadMesh] = list(cad_meshes) if cad_meshes else []
        self.total_scenes: int = 1 + len(self.cad_meshes)
        self.active_scene_idx: int = initial_scene_idx % self.total_scenes
        self.two_sided_cad: bool = False
        self.rubik_offset_mm: np.ndarray = np.zeros(3, dtype=np.float64)

        # Siatki 3 kostek Rubika
        self.center_cube_mesh = build_rubik_mesh(CUBE_CENTER_POS)
        self.left_cube_mesh   = build_rubik_mesh(CUBE_LEFT_POS)
        self.right_cube_mesh  = build_rubik_mesh(CUBE_RIGHT_POS)

        # Prekalkulacja geometrii siatki stołu (oczko 50x50 mm)
        grid_pts = []
        grid_styles = []
        for z_grid in np.arange(0.0, -TABLE_DEPTH_MM - 1.0, -50.0):
            grid_pts.append([-300.0, TABLE_Y, z_grid])
            grid_pts.append([300.0, TABLE_Y, z_grid])
            col_line = (120, 130, 145) if abs(z_grid) < 1e-3 else (50, 54, 62)
            thick = 2 if abs(z_grid) < 1e-3 else 1
            grid_styles.append((col_line, thick))

        for x_grid in np.arange(-250.0, 251.0, 50.0):
            grid_pts.append([x_grid, TABLE_Y, 0.0])
            grid_pts.append([x_grid, TABLE_Y, ROOM_BACK_Z])
            col_line = (90, 100, 115) if abs(x_grid) < 1e-3 else (64, 68, 76)
            thick = 2 if abs(x_grid) < 1e-3 else 1
            grid_styles.append((col_line, thick))

        self.grid_lines_3d = np.array(grid_pts, dtype=np.float64)
        self.grid_styles = grid_styles
        self._last_render_t: Optional[float] = None
        self._fps_smooth: float = 0.0

    @property
    def active_cad_mesh(self) -> Optional[CadMesh]:
        """Zwraca aktywny model CAD lub None, jeśli wybrana jest scena kostek Rubika."""
        if self.active_scene_idx == 0:
            return None
        return self.cad_meshes[self.active_scene_idx - 1]

    def current_scene_label(self) -> str:
        mesh = self.active_cad_mesh
        if mesh is None:
            return "Kostki Rubika 57mm"
        return f"CAD: {mesh.name}"

    def next_scene(self) -> str:
        """Przełącza na kolejną scenę."""
        self.active_scene_idx = (self.active_scene_idx + 1) % self.total_scenes
        label = self.current_scene_label()
        print(f"[Scena {self.active_scene_idx + 1}/{self.total_scenes}] {label}")
        return label

    def prev_scene(self) -> str:
        """Przełącza na poprzednią scenę."""
        self.active_scene_idx = (self.active_scene_idx - 1) % self.total_scenes
        label = self.current_scene_label()
        print(f"[Scena {self.active_scene_idx + 1}/{self.total_scenes}] {label}")
        return label

    def toggle_cad_up_axis(self) -> None:
        """Przełącza oś pionową aktywnego modelu CAD (Y-up <-> Z-up) przy zachowaniu skali 1:1 mm."""
        mesh = self.active_cad_mesh
        if mesh is None:
            return
        mesh.toggle_up_axis()
        axis_name = "Z-up -> Y-up" if mesh.z_up else "Y-up"
        dx, dy, dz = mesh.dims_mm
        print(f"[CAD] Os pionowa '{mesh.name}': {axis_name} | Wymiary 1:1: {dx:.1f}x{dy:.1f}x{dz:.1f} mm")

    def rotate_cad_yaw(self) -> None:
        """Obraca aktywny model CAD o 90 stopni wokół pionowej osi stołu (Y)."""
        mesh = self.active_cad_mesh
        if mesh is None:
            return
        mesh.rotate_yaw_90()
        print(f"[CAD] Obrot '{mesh.name}' na stole: {mesh.yaw_steps * 90} st")

    def toggle_two_sided_cad(self) -> None:
        """Włącza/wyłącza dwustronne rysowanie ścianek dla cienkich powierzchni CAD."""
        self.two_sided_cad = not self.two_sided_cad
        state = "WLACZONE" if self.two_sided_cad else "WYLACZONE (backface culling)"
        print(f"[CAD] Rysowanie dwustronne scianek: {state}")

    def move_active_object(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        """Przesuwa swobodnie aktywny obiekt (również przed płaszczyznę ekranu Z > 0)."""
        mesh = self.active_cad_mesh
        if mesh is None:
            self.rubik_offset_mm = self.rubik_offset_mm + np.array([dx, dy, dz], dtype=np.float64)
        else:
            mesh.translate(dx=dx, dy=dy, dz=dz)

    def reset_active_object_position(self) -> None:
        """Przywraca domyślną pozycję aktywnego obiektu na blacie stołu."""
        mesh = self.active_cad_mesh
        if mesh is None:
            self.rubik_offset_mm = np.zeros(3, dtype=np.float64)
            print("[Scena] Zresetowano pozycje kostek Rubika.")
        else:
            mesh.reset_offset()
            print(f"[CAD] Zresetowano pozycje modelu '{mesh.name}'.")

    def project(self, points_3d: np.ndarray, eye_pos: np.ndarray) -> np.ndarray:
        """Rzutuje punkty 3D na piksele okna w oparciu o pozycję oka."""
        return project_off_axis(
            points_3d=points_3d,
            eye_pos=eye_pos,
            win_w=self.win_w,
            win_h=self.win_h,
            screen_w_mm=self.screen_w_mm,
            screen_h_mm=self.screen_h_mm,
        )

    def _draw_screen_frame_z0(self, canvas: np.ndarray) -> None:
        """Rysuje ramkę wirtualnego okna oraz linię styku stołu z szybą dokładnie w warstwie Z = 0."""
        cv2.rectangle(canvas, (0, 0), (self.win_w - 1, self.win_h - 1), (180, 180, 180), 3)
        cv2.line(canvas, (0, self.win_h - 2), (self.win_w, self.win_h - 2), (0, 240, 255), 4)

    @staticmethod
    def _draw_rubik_poly_list(canvas: np.ndarray, polys: List[dict]) -> None:
        for poly_item in polys:
            cv2.fillPoly(canvas, [poly_item['base_poly']], COLOR_BLACK)
            cv2.polylines(canvas, [poly_item['base_poly']], isClosed=True, color=(10, 10, 10), thickness=2, lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, poly_item['stickers'], poly_item['sticker_col'])
            cv2.polylines(canvas, poly_item['stickers'], isClosed=True, color=(15, 15, 15), thickness=1, lineType=cv2.LINE_AA)

    def _render_rubik_scene(self, canvas: np.ndarray, eye_pos: np.ndarray) -> None:
        """Renderuje scenę testową trzech kostek Rubika 57 mm z podziałem na Z <= 0 i Z > 0."""
        render_polys = []
        all_cubes = [
            ("Centralna", self.center_cube_mesh),
            ("Lewa", self.left_cube_mesh),
            ("Prawa", self.right_cube_mesh),
        ]

        left_visible = False
        right_visible = False
        offset = self.rubik_offset_mm
        near_limit_z = max(float(eye_pos[2]), 80.0) - NEAR_PLANE_CLEARANCE_MM

        for cube_name, cube_mesh in all_cubes:
            for face_data in cube_mesh:
                quad_3d = face_data['base_quad'] + offset
                if float(quad_3d[:, 2].max()) >= near_limit_z:
                    continue

                normal = face_data['normal']
                center = face_data['center'] + offset
                view_vec = eye_pos - center

                if np.dot(normal, view_vec) > 0:
                    dist = float(np.linalg.norm(view_vec))
                    proj_base = self.project(quad_3d, eye_pos)
                    proj_stickers = list(
                        self.project((face_data['stickers_arr'] + offset).reshape(-1, 3), eye_pos).reshape(9, 4, 2)
                    )

                    if cube_name == "Lewa":
                        for pt in proj_base:
                            if 0 <= pt[0] < self.win_w and 0 <= pt[1] < self.win_h:
                                left_visible = True
                    elif cube_name == "Prawa":
                        for pt in proj_base:
                            if 0 <= pt[0] < self.win_w and 0 <= pt[1] < self.win_h:
                                right_visible = True

                    render_polys.append({
                        'dist': dist,
                        'center_z': float(center[2]),
                        'base_poly': proj_base,
                        'stickers': proj_stickers,
                        'sticker_col': face_data['sticker_col'],
                    })

        render_polys.sort(key=lambda item: item['dist'], reverse=True)
        behind_polys = [p for p in render_polys if p['center_z'] <= 0.0]
        front_polys = [p for p in render_polys if p['center_z'] > 0.0]

        # 1. Ścianki za szybą (Z <= 0)
        self._draw_rubik_poly_list(canvas, behind_polys)
        # 2. Płaszczyzna szyby ekranu i krawędź blatu (Z = 0)
        self._draw_screen_frame_z0(canvas)
        # 3. Ścianki wysunięte przed ekran (Z > 0) rysowane NA WIERZCHU ramki Z = 0
        self._draw_rubik_poly_list(canvas, front_polys)

        # HUD sceny mierzalnej
        scene_prefix = f"[1/{self.total_scenes}] " if self.total_scenes > 1 else ""
        cv2.putText(
            canvas,
            f"{scene_prefix}SCENA MIERZALNA: KOSTKI RUBIKA 57mm (1:1)",
            (25, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        t_eye = f"Pozycja oka: X: {eye_pos[0]:+5.1f} mm | Y: {eye_pos[1]:+5.1f} mm | Z: {eye_pos[2]:5.1f} mm"
        cv2.putText(canvas, t_eye, (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "Kostka centralna (Z=0mm przy szybie): WIDOCZNA",
            (25, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (100, 255, 100),
            2,
            cv2.LINE_AA,
        )

        col_l = (100, 255, 100) if left_visible else (140, 140, 150)
        status_l = "WIDOCZNA!" if left_visible else "UKRYTA (wychyl sie w PRAWO!)"
        cv2.putText(
            canvas,
            f"Lewa kostka (X=-205mm): {status_l}",
            (25, 126),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col_l,
            2,
            cv2.LINE_AA,
        )

        col_r = (100, 255, 100) if right_visible else (140, 140, 150)
        status_r = "WIDOCZNA!" if right_visible else "UKRYTA (wychyl sie w LEWO!)"
        cv2.putText(
            canvas,
            f"Prawa kostka (X=+205mm): {status_r}",
            (25, 152),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col_r,
            2,
            cv2.LINE_AA,
        )

        if np.linalg.norm(offset) > 1e-3:
            cv2.putText(
                canvas,
                f"Przesuniecie: dX={offset[0]:+.0f} | dY={offset[1]:+.0f} | dZ={offset[2]:+.0f} mm ([0] reset)",
                (25, 178),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

        scene_hint = f" | [n/p] Scena ({len(self.cad_meshes)} CAD)" if self.total_scenes > 1 else ""
        cv2.putText(
            canvas,
            f"[f] Pelny ekran | [Strzalki] Przod/Tyl/Boki | [Spacja/Shift] Gora/Dol | [0] Reset{scene_hint}",
            (25, self.win_h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (170, 210, 220),
            1,
            cv2.LINE_AA,
        )

    def _render_cad_scene(self, canvas: np.ndarray, mesh: CadMesh, eye_pos: np.ndarray) -> None:
        """Renderuje siatkę trójkątów modelu CAD z podziałem na warstwy Z <= 0 oraz Z > 0 (przed ekranem)."""
        near_limit_z = max(float(eye_pos[2]), 80.0) - NEAR_PLANE_CLEARANCE_MM
        verts_z = mesh.vertices[:, 2]
        near_ok = verts_z[mesh.faces].max(axis=1) < near_limit_z

        view_vecs = eye_pos - mesh.centers
        if self.two_sided_cad:
            cull_ok = np.ones(len(mesh.faces), dtype=bool)
        else:
            cull_ok = np.einsum("ij,ij->i", mesh.normals, view_vecs) > 0.0
            if not np.any(cull_ok):
                cull_ok = np.ones(len(mesh.faces), dtype=bool)

        vis_mask = cull_ok & near_ok
        drawn_count = 0

        if np.any(vis_mask):
            proj_verts = self.project(mesh.vertices, eye_pos)
            vis_faces = mesh.faces[vis_mask]
            vis_tris = proj_verts[vis_faces]

            xs = vis_tris[:, :, 0]
            ys = vis_tris[:, :, 1]
            in_view = (
                (xs.max(axis=1) >= 0)
                & (xs.min(axis=1) < self.win_w)
                & (ys.max(axis=1) >= 0)
                & (ys.min(axis=1) < self.win_h)
            )

            drawn_count = int(np.count_nonzero(in_view))
            if drawn_count > 0:
                vis_tris = vis_tris[in_view]
                vis_views = view_vecs[vis_mask][in_view]
                vis_cols = mesh.shaded_colors_bgr[vis_mask][in_view]
                vis_cz = mesh.centers[vis_mask][in_view, 2]

                dists_sq = np.einsum("ij,ij->i", vis_views, vis_views)
                order = np.argsort(dists_sq)[::-1]

                sorted_tris = np.ascontiguousarray(vis_tris[order], dtype=np.int32)
                sorted_cols = vis_cols[order].tolist()
                sorted_cz = vis_cz[order]

                # 1. Trójkąty za szybą ekranu (Z <= 0)
                for idx in range(drawn_count):
                    if sorted_cz[idx] <= 0.0:
                        cv2.fillConvexPoly(canvas, sorted_tris[idx], sorted_cols[idx], lineType=cv2.LINE_8)

                # 2. Ramka okna i linia styku stołu z szybą (płaszczyzna Z = 0)
                self._draw_screen_frame_z0(canvas)

                # 3. Trójkąty wysunięte PRZED ekran (Z > 0) - rysowane na wierzchu ramki Z = 0
                for idx in range(drawn_count):
                    if sorted_cz[idx] > 0.0:
                        cv2.fillConvexPoly(canvas, sorted_tris[idx], sorted_cols[idx], lineType=cv2.LINE_8)
            else:
                self._draw_screen_frame_z0(canvas)
        else:
            self._draw_screen_frame_z0(canvas)

        # HUD diagnostyczny modelu CAD
        cv2.putText(
            canvas,
            f"[{self.active_scene_idx + 1}/{self.total_scenes}] SCENA CAD: {mesh.name} (1:1 mm)",
            (25, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        t_eye = f"Pozycja oka: X: {eye_pos[0]:+5.1f} mm | Y: {eye_pos[1]:+5.1f} mm | Z: {eye_pos[2]:5.1f} mm"
        cv2.putText(canvas, t_eye, (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA)

        dx, dy, dz = mesh.dims_mm
        cv2.putText(
            canvas,
            f"Wymiary 1:1: {dx:.1f} x {dy:.1f} x {dz:.1f} mm (oczko siatki stolu: 50x50 mm)",
            (25, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (100, 255, 100),
            2,
            cv2.LINE_AA,
        )

        axis_str = "Z-up" if mesh.z_up else "Y-up"
        cull_str = "2-stronne" if self.two_sided_cad else "1-stronne"
        cv2.putText(
            canvas,
            f"Trojkaty: {drawn_count}/{len(mesh.faces)} | Os: {axis_str} | Obrot: {mesh.yaw_steps * 90} st | {cull_str}",
            (25, 126),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (195, 200, 210),
            1,
            cv2.LINE_AA,
        )

        ox, oy, oz = mesh.user_offset_mm
        max_z = float(verts_z.max())
        min_y = float(mesh.vertices[:, 1].min())
        if np.linalg.norm(mesh.user_offset_mm) > 1e-3 or max_z > 0.0:
            front_info = ""
            if max_z > 1.0:
                lift_hint = " -> uzyj [Spacja], by uniesc nad dolna ramke" if min_y < -45.0 else ""
                front_info = f" | PRZED EKRANEM (Z={max_z:+.0f} mm){lift_hint}"
            cv2.putText(
                canvas,
                f"Przesuniecie: dX={ox:+.0f} | dY={oy:+.0f} | dZ={oz:+.0f} mm ([0] reset){front_info}",
                (25, 152),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            canvas,
            "[f] Pelny ekran | [Strzalki] Przod/Tyl/Boki | [Spacja/Shift] Gora/Dol | [0] Reset | [n/p] Scena | [u/r] Os/Obrot",
            (25, self.win_h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (170, 210, 220),
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        eye_pos: np.ndarray,
        camera_frame: Optional[np.ndarray] = None,
        fps: Optional[float] = None,
        frame_time_ms: Optional[float] = None,
    ) -> np.ndarray:
        """Renderuje pełną klatkę wirtualnego okna ze sceną 3D, stołem, licznikiem FPS i opcjonalnym PiP."""
        now = time.perf_counter()
        if self._last_render_t is not None:
            dt_r = max(now - self._last_render_t, 1e-4)
            inst_fps = 1.0 / dt_r
            if self._fps_smooth <= 0.0:
                self._fps_smooth = inst_fps
            else:
                self._fps_smooth += (inst_fps - self._fps_smooth) * 0.15
        self._last_render_t = now
        display_fps = fps if (fps is not None and fps > 0.0) else self._fps_smooth

        canvas = np.zeros((self.win_h, self.win_w, 3), dtype=np.uint8)
        canvas[:] = (35, 38, 44)  # Ciemnografitowe tło pokoju

        # 1. Tylna ściana pokoju
        room_w = 400.0
        wall_pts = np.array([
            [-room_w, TABLE_Y, ROOM_BACK_Z],
            [ room_w, TABLE_Y, ROOM_BACK_Z],
            [ room_w, TABLE_Y + 300.0, ROOM_BACK_Z],
            [-room_w, TABLE_Y + 300.0, ROOM_BACK_Z],
        ])
        pts_wall = self.project(wall_pts, eye_pos)
        cv2.fillPoly(canvas, [pts_wall], (28, 30, 35))

        # 2. Siatka stołu (zwektoryzowane rzutowanie jednym wywołaniem)
        pts_gl = self.project(self.grid_lines_3d, eye_pos)
        for idx, (col_line, thick) in enumerate(self.grid_styles):
            p0 = (int(pts_gl[2 * idx, 0]), int(pts_gl[2 * idx, 1]))
            p1 = (int(pts_gl[2 * idx + 1, 0]), int(pts_gl[2 * idx + 1, 1]))
            cv2.line(canvas, p0, p1, col_line, thick, cv2.LINE_AA)

        # 3. Aktywna scena 3D (wewnętrznie rozdziela Z <= 0, ramkę Z = 0 oraz obiekty przed ekranem Z > 0)
        cad_mesh = self.active_cad_mesh
        if cad_mesh is None:
            self._render_rubik_scene(canvas, eye_pos)
        else:
            self._render_cad_scene(canvas, cad_mesh, eye_pos)

        # 4. Wskaźnik klatkażu (FPS) w prawym górnym rogu okna 3D
        fps_col = (80, 255, 80) if display_fps >= 45.0 else ((0, 220, 255) if display_fps >= 25.0 else (60, 60, 255))
        fps_text = (
            f"FPS: {display_fps:4.1f} ({frame_time_ms:4.1f} ms)"
            if frame_time_ms is not None and frame_time_ms > 0.0
            else f"FPS: {display_fps:4.1f}"
        )
        cv2.putText(canvas, fps_text, (self.win_w - 280, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_col, 2, cv2.LINE_AA)

        # 5. Miniaturowy podgląd kamery PiP
        if camera_frame is not None:
            pip_w, pip_h = 240, 135
            pip_frame = cv2.flip(cv2.resize(camera_frame, (pip_w, pip_h)), 1)
            canvas[self.win_h - pip_h - 15:self.win_h - 15, self.win_w - pip_w - 15:self.win_w - 15] = pip_frame
            cv2.rectangle(
                canvas,
                (self.win_w - pip_w - 15, self.win_h - pip_h - 15),
                (self.win_w - 15, self.win_h - 15),
                (0, 240, 255),
                1,
            )

        return canvas
