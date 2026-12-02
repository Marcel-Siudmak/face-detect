import argparse
from pathlib import Path
import sys
import time
from typing import Optional

# Upewnij się, że katalog główny projektu jest w sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.cad_loader import discover_cad_scenes
from src.camera import init_camera, select_camera_source
from src.config import (
    OBJECT_HOLD_SPEED_MM_S,
    OBJECT_MOVE_STEP_MM,
    SCENES_DIR,
    WIN_H,
    WIN_W,
)
from src.protocol import HeadTrackerUDPClient
from src.renderer_offaxis import VirtualWindowRenderer
from src.tracker import FaceTracker

WINDOW_TITLE = "Virtual Window 3D - Off-Axis (1:1 mm)"

# Wieloplatformowe kody klawiszy specjalnych z cv2.waitKeyEx (macOS Cocoa, Linux X11/Qt, Windows)
_UP_ARROW_CODES = {63232, 65362, 2490368, 0}
_DOWN_ARROW_CODES = {63233, 65364, 2621440, 1}
_LEFT_ARROW_CODES = {63234, 65361, 2424832, 2}
_RIGHT_ARROW_CODES = {63235, 65363, 2555904, 3}
_SHIFT_KEY_CODES = {65505, 65506, 0x100000, 0xA00000, 0xA10000}


class MacShiftPoller:
    """Odczytuje stan klawisza Shift na macOS przez AppKit NSEvent.modifierFlags.

    W natywnym oknie Cocoa OpenCV samodzielne wciśnięcie klawisza Shift nie generuje znaku w waitKeyEx,
    dlatego odpytujemy flagę modyfikatora własnego procesu aplikacji (bez wymogu uprawnień Accessibility).
    """

    _NS_SHIFT_MASK = 1 << 17  # NSEventModifierFlagShift

    def __init__(self) -> None:
        self._available = False
        self._prev_down = False
        self._press_start_t = 0.0
        self._last_poll_t = 0.0

        if sys.platform != "darwin":
            return
        try:
            import ctypes

            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p

            msg_send = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
                ("objc_msgSend", objc)
            )
            ns_event_cls = objc.objc_getClass(b"NSEvent")
            mod_flags_sel = objc.sel_registerName(b"modifierFlags")
            if ns_event_cls and mod_flags_sel:
                self._msg_send = msg_send
                self._ns_event_cls = ns_event_cls
                self._mod_flags_sel = mod_flags_sel
                self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def is_shift_down(self) -> bool:
        if not self._available:
            return False
        try:
            flags = int(self._msg_send(self._ns_event_cls, self._mod_flags_sel))
            return bool(flags & self._NS_SHIFT_MASK)
        except Exception:
            return False

    def poll_dy(
        self,
        now: float,
        step_mm: float = OBJECT_MOVE_STEP_MM,
        hold_speed_mm_s: float = OBJECT_HOLD_SPEED_MM_S,
    ) -> float:
        """Zwraca przesunięcie w dół (-Y w mm): skok przy naciśnięciu i płynny ruch po przytrzymaniu."""
        down = self.is_shift_down()
        dt = max(0.0, min(now - self._last_poll_t, 0.1)) if self._last_poll_t > 0.0 else 0.0
        self._last_poll_t = now

        if not down:
            self._prev_down = False
            return 0.0

        if not self._prev_down:
            self._prev_down = True
            self._press_start_t = now
            return -step_mm

        if (now - self._press_start_t) >= 0.25:
            return -hold_speed_mm_s * dt
        return 0.0


def decode_key_command(raw_key: int, mac_shift_down: bool = False) -> Optional[str]:
    """Tłumaczy surowy kod z cv2.waitKeyEx na nazwę akcji bez kolizji z kodami rozszerzonymi."""
    if raw_key < 0:
        return None

    low16 = raw_key & 0xFFFF

    # 1. Strzałki i klawisz Shift (z obsługą masek modyfikatorów X11 np. NumLock w górnych bitach)
    if raw_key in _UP_ARROW_CODES or (raw_key > 255 and low16 in (0xF700, 0xFF52)):
        return "move_forward"
    if raw_key in _DOWN_ARROW_CODES or (raw_key > 255 and low16 in (0xF701, 0xFF54)):
        return "move_backward"
    if raw_key in _LEFT_ARROW_CODES or (raw_key > 255 and low16 in (0xF702, 0xFF51)):
        return "move_left"
    if raw_key in _RIGHT_ARROW_CODES or (raw_key > 255 and low16 in (0xF703, 0xFF53)):
        return "move_right"
    if raw_key in _SHIFT_KEY_CODES or (raw_key > 255 and low16 in (0xFFE1, 0xFFE2)):
        return "move_down"

    # 2. Standardowe klawisze ASCII (tylko gdy dolne 16 bitów mieści się w zakresie ASCII <= 127)
    if low16 > 127:
        return None

    if low16 in (ord("q"), 27):
        return "quit"
    if low16 == ord("f"):
        return "toggle_fullscreen"
    if low16 == 32:  # Spacja
        return None if mac_shift_down else "move_up"
    if low16 == ord("0"):
        return "reset_pos"
    if low16 in (ord("n"), ord("]")):
        return "next_scene"
    if low16 in (ord("p"), ord("[")):
        return "prev_scene"
    if low16 == ord("u"):
        return "toggle_up_axis"
    if low16 == ord("r"):
        return "rotate_yaw"
    if low16 == ord("b"):
        return "toggle_two_sided"
    if low16 == ord("1"):
        return "toggle_horiz"
    if low16 == ord("2"):
        return "toggle_vert"
    if low16 == ord("3"):
        return "toggle_gaze"
    if low16 == ord("c"):
        return "calibrate"
    if low16 == ord("l"):
        return "toggle_log"
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Wirtualne Okno 3D (Fish-tank VR) z rzutowaniem off-axis, śledzeniem głowy i importem CAD."
    )
    parser.add_argument("--udp", action="store_true", help="Włącz równoczesne nadawanie pozy przez UDP (127.0.0.1:4242)")
    parser.add_argument("--port", type=int, default=4242, help="Port UDP (domyślnie 4242)")
    parser.add_argument("--no-pip", action="store_true", help="Ukryj podgląd kamery PiP w rogu okna")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Indeks kamery (pomija interaktywne menu wyboru przy starcie)",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Uruchom okno w trybie pełnoekranowym (idealne zgranie krawędzi blatu Z=0 z dolną ramką ekranu)",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Ścieżka do pliku CAD (.stl lub .obj), który ma zostać otwarty na starcie",
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        default=SCENES_DIR,
        help="Katalog ze scenami CAD .stl / .obj (domyślnie: scenes/)",
    )
    args = parser.parse_args()

    print("=== Inicjalizacja Wirtualnego Okna 3D ===")
    cam_idx = args.camera if args.camera is not None else select_camera_source()

    cad_meshes, selected_idx = discover_cad_scenes(
        scenes_dir=args.scenes_dir,
        extra_scene_path=args.scene,
    )
    initial_scene_idx = (selected_idx + 1) if selected_idx is not None else 0

    cap = init_camera(camera_index=cam_idx)
    tracker = FaceTracker()
    renderer = VirtualWindowRenderer(
        win_w=WIN_W,
        win_h=WIN_H,
        cad_meshes=cad_meshes,
        initial_scene_idx=initial_scene_idx,
    )
    shift_poller = MacShiftPoller()

    udp_client = None
    if args.udp:
        udp_client = HeadTrackerUDPClient(port=args.port)
        print(f"[+] Nadawanie UDP aktywne na 127.0.0.1:{args.port}")

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, WIN_W, WIN_H)
    is_fullscreen = bool(args.fullscreen)
    if is_fullscreen:
        cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    default_eye = np.array([0.0, 0.0, 500.0], dtype=np.float64)
    step = OBJECT_MOVE_STEP_MM

    print("\n[Sterowanie obiektami 3D i oknem]")
    print(" 'f'                  - włącz/wyłącz pełny ekran (zgrywa wirtualny blat Z=0 z dolną ramką matrycy)")
    print(" Strzałki Góra / Dół  - przesuń obiekt w przód (w głąb stołu) / do siebie (także PRZED ekran Z > 0!)")
    print(" Strzałki Lewo / Prawo- przesuń obiekt w lewo / w prawo")
    print(" Spacja / Shift       - przesuń obiekt w górę / w dół")
    print(" '0'                  - reset pozycji obiektu na środek blatu")
    print(" 'n' / 'p'            - następna / poprzednia scena (Kostki Rubika + modele z scenes/)")
    print(" 'u'                  - przełącz oś pionową modelu CAD (Y-up <-> Z-up, skala 1:1 bez zmian)")
    print(" 'r'                  - obróć model CAD o 90 st na blacie stołu")
    print(" 'b'                  - włącz/wyłącz rysowanie 2-stronne ścianek CAD")
    print("\n[Sterowanie trackerem]")
    print(" '1' / '2' / '3'      - włącz/wyłącz warstwy intencji (X / Y+Roll / Gaze+Velocity+Wink)")
    print(" 'c'                  - kalibracja neutralnej pozycji głowy (X, Y)")
    print(" 'l'                  - zapis logów diagnostycznych do intent_debug_log.csv")
    print(" 'q' / ESC            - wyjście z programu\n")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            pose = tracker.process_frame(frame)
            eye_pos = pose.cam_pos if pose.is_valid else default_eye

            if udp_client is not None:
                if pose.is_valid:
                    udp_client.send_pose(
                        x_mm=float(pose.cam_pos[0]),
                        y_mm=float(pose.cam_pos[1]),
                        z_mm=float(pose.cam_pos[2]),
                        yaw=pose.yaw_deg,
                        pitch=pose.pitch_deg,
                        roll=pose.roll_deg,
                        is_valid=True,
                    )
                else:
                    udp_client.send_pose(is_valid=False)

            pip_img = None if args.no_pip else frame
            canvas = renderer.render(
                eye_pos=eye_pos,
                camera_frame=pip_img,
                fps=pose.fps,
                frame_time_ms=pose.frame_time_ms,
            )

            cv2.imshow(WINDOW_TITLE, canvas)

            raw_key = cv2.waitKeyEx(1)
            now = time.perf_counter()

            # Obsługa klawisza Shift na macOS (ruch w dół przy naciśnięciu lub przytrzymaniu bez innych klawiszy)
            mac_shift_down = shift_poller.is_shift_down()
            if shift_poller.available:
                shift_dy = shift_poller.poll_dy(now, step_mm=step, hold_speed_mm_s=OBJECT_HOLD_SPEED_MM_S)
                if shift_dy != 0.0 and raw_key < 0:
                    renderer.move_active_object(dy=shift_dy)

            cmd = decode_key_command(raw_key, mac_shift_down=mac_shift_down)
            if cmd == "quit":
                break
            elif cmd == "toggle_fullscreen":
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, prop)
                if not is_fullscreen:
                    cv2.resizeWindow(WINDOW_TITLE, WIN_W, WIN_H)
            elif cmd == "move_forward":
                renderer.move_active_object(dz=-step)
            elif cmd == "move_backward":
                renderer.move_active_object(dz=step)
            elif cmd == "move_left":
                renderer.move_active_object(dx=-step)
            elif cmd == "move_right":
                renderer.move_active_object(dx=step)
            elif cmd == "move_up":
                renderer.move_active_object(dy=step)
            elif cmd == "move_down":
                renderer.move_active_object(dy=-step)
            elif cmd == "reset_pos":
                renderer.reset_active_object_position()
            elif cmd == "next_scene":
                renderer.next_scene()
            elif cmd == "prev_scene":
                renderer.prev_scene()
            elif cmd == "toggle_up_axis":
                renderer.toggle_cad_up_axis()
            elif cmd == "rotate_yaw":
                renderer.rotate_cad_yaw()
            elif cmd == "toggle_two_sided":
                renderer.toggle_two_sided_cad()
            elif cmd == "toggle_horiz":
                tracker.toggle_horizontal_intent()
            elif cmd == "toggle_vert":
                tracker.toggle_vertical_intent()
            elif cmd == "toggle_gaze":
                tracker.toggle_gaze_intent()
            elif cmd == "calibrate":
                tracker.calibrate_neutral_y()
            elif cmd == "toggle_log":
                tracker.toggle_logging()
    finally:
        if udp_client is not None:
            udp_client.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
