from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from src.cad_loader import (
    discover_cad_scenes,
    load_obj,
    load_stl,
)
from src.config import (
    CAD_MIN_GLASS_CLEARANCE_MM,
    NEAR_PLANE_CLEARANCE_MM,
    SCENES_DIR,
    TABLE_Y,
    WIN_H,
    WIN_W,
)
from src.renderer_offaxis import VirtualWindowRenderer


def test_sample_binary_stl_exact_1to1_scale():
    sample_stl = SCENES_DIR / "uchwyt_testowy_100x60mm.stl"
    assert sample_stl.is_file()

    mesh = load_stl(sample_stl)
    dx, dy, dz = mesh.dims_mm

    assert dx == pytest.approx(100.0, abs=1e-3)
    assert dy == pytest.approx(60.0, abs=1e-3)
    assert dz == pytest.approx(50.0, abs=1e-3)

    # Wycentrowanie w X, postawienie na TABLE_Y i bezpieczny odstęp za szybą Z = 0
    mins = mesh.vertices.min(axis=0)
    maxs = mesh.vertices.max(axis=0)
    assert 0.5 * (mins[0] + maxs[0]) == pytest.approx(0.0, abs=1e-5)
    assert mins[1] == pytest.approx(TABLE_Y, abs=1e-5)
    assert maxs[2] <= -CAD_MIN_GLASS_CLEARANCE_MM + 1e-5


def test_ascii_stl_and_deep_model_glass_clearance(tmp_path: Path):
    # Prostopadłościan o głębokości 400 mm (wymaga odsunięcia za szybę Z <= -20 mm)
    ascii_stl = tmp_path / "belka_40x30x400.stl"
    ascii_stl.write_text(
        """solid belka
  facet normal 0 0 1
    outer loop
      vertex 10 20 0
      vertex 50 20 0
      vertex 50 50 0
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex 10 20 -400
      vertex 50 50 -400
      vertex 50 20 -400
    endloop
  endfacet
endsolid belka
""",
        encoding="utf-8",
    )

    mesh = load_stl(ascii_stl)
    assert mesh.dims_mm == pytest.approx((40.0, 30.0, 400.0), abs=1e-4)
    assert mesh.vertices[:, 1].min() == pytest.approx(TABLE_Y, abs=1e-5)
    assert mesh.vertices[:, 2].max() == pytest.approx(-CAD_MIN_GLASS_CLEARANCE_MM, abs=1e-5)


def test_obj_with_quads_and_mtl_colors(tmp_path: Path):
    mtl_file = tmp_path / "kolory.mtl"
    mtl_file.write_text(
        """newmtl CzerwonyDetal
Kd 1.0 0.0 0.0
""",
        encoding="utf-8",
    )

    # Pojedynczy czworokąt 80x40 mm w płaszczyźnie Z=0 z indeksami v/vt/vn
    obj_file = tmp_path / "plytka.obj"
    obj_file.write_text(
        """mtllib kolory.mtl
v 0.0 0.0 0.0
v 80.0 0.0 0.0
v 80.0 40.0 0.0
v 0.0 40.0 0.0
usemtl CzerwonyDetal
f 1/1/1 2/2/1 3/3/1 4/4/1
""",
        encoding="utf-8",
    )

    mesh = load_obj(obj_file)
    assert len(mesh.faces) == 2  # czworokąt rozbity na 2 trójkąty
    assert mesh.dims_mm == pytest.approx((80.0, 40.0, 0.0), abs=1e-5)
    # W BGR kolor czerwony (RGB 1,0,0) ma składową R (indeks 2) znacznie wyższą niż B i G
    assert np.all(mesh.base_colors_bgr[:, 2] == 255)
    assert np.all(mesh.base_colors_bgr[:, 0] == 0)
    assert np.all(mesh.shaded_colors_bgr[:, 2] > 80)


def test_axis_toggle_and_rotation_preserve_exact_1to1_dimensions():
    mesh = load_stl(SCENES_DIR / "uchwyt_testowy_100x60mm.stl")
    assert mesh.dims_mm == pytest.approx((100.0, 60.0, 50.0), abs=1e-3)

    # Przełączenie na Z-up zamienia wysokość Y (60) z głębokością Z (50) bez skalowania
    mesh.toggle_up_axis()
    assert mesh.z_up is True
    assert mesh.dims_mm == pytest.approx((100.0, 50.0, 60.0), abs=1e-3)
    assert mesh.vertices[:, 1].min() == pytest.approx(TABLE_Y, abs=1e-5)

    # Powrót do Y-up i obrót o 90 stopni wokół pionowej osi stołu
    mesh.toggle_up_axis()
    mesh.rotate_yaw_90()
    assert mesh.dims_mm == pytest.approx((50.0, 60.0, 100.0), abs=1e-3)
    assert mesh.vertices[:, 1].min() == pytest.approx(TABLE_Y, abs=1e-5)


def test_high_poly_simplification_preserves_outer_bounds(tmp_path: Path):
    # Siatka falista 50x50 kwadratów = 5000 trójkątów -> wymuszenie limitu max_faces=600
    xs = np.linspace(-60.0, 60.0, 51)
    zs = np.linspace(-40.0, 40.0, 51)
    verts = []
    for z in zs:
        for x in xs:
            y = 10.0 + 5.0 * np.sin(x * 0.1) * np.cos(z * 0.1)
            verts.append(f"v {x:.4f} {y:.4f} {z:.4f}")
    faces = []
    stride = 51
    for j in range(50):
        for i in range(50):
            i0 = j * stride + i + 1
            i1 = i0 + 1
            i2 = i0 + stride + 1
            i3 = i0 + stride
            faces.append(f"f {i0} {i1} {i2} {i3}")

    obj_path = tmp_path / "gesta_siatka.obj"
    obj_path.write_text("\n".join(verts + faces), encoding="utf-8")

    mesh = load_obj(obj_path, max_faces=600)
    assert mesh.source_face_count == 5000
    assert len(mesh.faces) <= 600
    assert mesh.dims_mm[0] == pytest.approx(120.0, abs=1e-3)
    assert mesh.dims_mm[2] == pytest.approx(80.0, abs=1e-3)


def test_renderer_scene_switching_and_offaxis_frames():
    meshes, selected = discover_cad_scenes(SCENES_DIR)
    assert len(meshes) >= 1
    assert selected is None

    renderer = VirtualWindowRenderer(win_w=WIN_W, win_h=WIN_H, cad_meshes=meshes)
    eye_center = np.array([0.0, 0.0, 500.0])
    eye_peek_right = np.array([120.0, 45.0, 460.0])

    # Scena 0: Kostki Rubika
    frame_rubik = renderer.render(eye_pos=eye_center, fps=60.0, frame_time_ms=16.6)
    assert frame_rubik.shape == (WIN_H, WIN_W, 3)
    assert frame_rubik.dtype == np.uint8

    # Przełączenie klawiszem 'n' na scenę CAD
    renderer.next_scene()
    assert renderer.active_cad_mesh is not None
    frame_cad_center = renderer.render(eye_pos=eye_center, fps=60.0, frame_time_ms=16.6)
    frame_cad_peek = renderer.render(eye_pos=eye_peek_right, fps=60.0, frame_time_ms=16.6)

    assert frame_cad_center.shape == (WIN_H, WIN_W, 3)
    assert not np.array_equal(frame_cad_center, frame_cad_peek)

    # Powrót do Kostek Rubika klawiszem 'p'
    renderer.prev_scene()
    assert renderer.active_cad_mesh is None


def test_moving_objects_in_front_of_screen_and_near_plane():
    meshes, _ = discover_cad_scenes(SCENES_DIR)
    renderer = VirtualWindowRenderer(win_w=WIN_W, win_h=WIN_H, cad_meshes=meshes)
    eye = np.array([0.0, 0.0, 500.0])

    # 1. Przesuwanie sceny Kostek Rubika (prawo +X, góra +Y, przód -Z)
    f_before = renderer.render(eye_pos=eye)
    renderer.move_active_object(dx=30.0, dy=20.0, dz=-40.0)
    assert renderer.rubik_offset_mm == pytest.approx([30.0, 20.0, -40.0])
    f_after = renderer.render(eye_pos=eye)
    assert not np.array_equal(f_before, f_after)

    renderer.reset_active_object_position()
    assert renderer.rubik_offset_mm == pytest.approx([0.0, 0.0, 0.0])

    # 2. Swobodne wysunięcie modelu CAD daleko PRZED ekran (Z > 0, bez sztucznej blokady +40 mm)
    renderer.next_scene()
    mesh = renderer.active_cad_mesh
    assert mesh is not None

    renderer.move_active_object(dx=0.0, dy=30.0, dz=280.0)
    assert float(mesh.vertices[:, 2].max()) > 150.0  # >15 cm przed szybą ekranu!

    # Przy Z > 0 i częściowym najściu na dolną krawędź, obiekt przykrywa żółtą linię Z=0 od przodu
    frame_popout = renderer.render(eye_pos=eye)
    assert frame_popout.shape == (WIN_H, WIN_W, 3)

    # Przy przeciągnięciu aż za oko (Z > eye_z) near-plane bezpiecznie odcina trójkąty bez błędu
    renderer.move_active_object(dz=600.0)
    assert float(mesh.vertices[:, 2].max()) > (eye[2] - NEAR_PLANE_CLEARANCE_MM)
    frame_clipped = renderer.render(eye_pos=eye)
    assert frame_clipped.shape == (WIN_H, WIN_W, 3)

    # Reset pozycji ('0') przywraca spoczynek na TABLE_Y za szybą
    renderer.reset_active_object_position()
    assert mesh.user_offset_mm == pytest.approx([0.0, 0.0, 0.0])
    assert float(mesh.vertices[:, 1].min()) == pytest.approx(TABLE_Y, abs=1e-5)
    assert float(mesh.vertices[:, 2].max()) < 0.0


def test_cross_platform_key_decoding(monkeypatch):
    import types

    # Atrapa modułu tracker na potrzeby lekkiego środowiska testowego bez mediapipe
    fake_tracker_mod = types.ModuleType("src.tracker")
    fake_tracker_mod.FaceTracker = object
    monkeypatch.setitem(sys.modules, "src.tracker", fake_tracker_mod)

    from apps.run_virtual_window import decode_key_command

    # macOS strzałki (Cocoa NSUp/Down/Left/RightArrowFunctionKey)
    assert decode_key_command(63232) == "move_forward"
    assert decode_key_command(63233) == "move_backward"
    assert decode_key_command(63234) == "move_left"
    assert decode_key_command(63235) == "move_right"

    # Linux X11 strzałki (również z włączonym NumLockiem 0x100000) oraz Shift
    assert decode_key_command(0x10FF52) == "move_forward"
    assert decode_key_command(0x10FF51) == "move_left"
    assert decode_key_command(65505) == "move_down"

    # Klawisz rozszerzony X11 F4 (0xFF71) nie może być błędnie rozpoznany jako 'q' (0x71)
    assert decode_key_command(0xFF71) is None
    assert decode_key_command(ord("q")) == "quit"

    # Spacja (góra) oraz wyciszenie Spacji, gdy na macOS wciśnięty jest Shift
    assert decode_key_command(32, mac_shift_down=False) == "move_up"
    assert decode_key_command(32, mac_shift_down=True) is None
    assert decode_key_command(ord("0")) == "reset_pos"
    assert decode_key_command(ord("f")) == "toggle_fullscreen"


def test_camera_selector_keys_and_builtin_preference():
    from src.camera import (
        CameraDeviceInfo,
        _is_builtin_camera_name,
        default_camera_list_position,
        parse_selector_key_bytes,
    )

    cams = [
        CameraDeviceInfo(
            index=0,
            name="iPhone (Marcel) Camera",
            unique_id="00008110-001234",
            is_builtin=_is_builtin_camera_name("iPhone (Marcel) Camera", "00008110-001234"),
        ),
        CameraDeviceInfo(
            index=1,
            name="FaceTime HD Camera",
            unique_id="BuiltInWideAngleCamera",
            is_builtin=_is_builtin_camera_name("FaceTime HD Camera", "BuiltInWideAngleCamera"),
        ),
    ]

    assert cams[0].is_builtin is False
    assert cams[1].is_builtin is True
    assert default_camera_list_position(cams) == 1

    assert parse_selector_key_bytes(b"\t") == "next"
    assert parse_selector_key_bytes(b"\x1b[B") == "next"
    assert parse_selector_key_bytes(b"\x1b[Z") == "prev"
    assert parse_selector_key_bytes(b"\x1b[A") == "prev"
    assert parse_selector_key_bytes(b"\r") == "confirm"
    assert parse_selector_key_bytes(b"\n") == "confirm"
    assert parse_selector_key_bytes(b"q") == "quit"


