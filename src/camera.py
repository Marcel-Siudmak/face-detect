from dataclasses import dataclass
import os
from pathlib import Path
import select
import sys
import threading
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import CAMERA_HEIGHT, CAMERA_WIDTH


@dataclass(frozen=True)
class CameraDeviceInfo:
    """Opis dostępnego źródła wideo zgodny z indeksowaniem OpenCV."""

    index: int
    name: str
    unique_id: str = ""
    is_builtin: bool = False


class ThreadedCamera:
    """Bezlagowy chwytacz klatek w osobnym wątku, eliminujący kolejkowanie w buforze AVFoundation."""

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._cond = threading.Condition()
        self._running = True
        self._frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._last_returned_seq = 0
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running and self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                with self._cond:
                    self._running = False
                    self._cond.notify_all()
                break
            with self._cond:
                self._frame = frame
                self._frame_seq += 1
                self._cond.notify_all()

    def isOpened(self) -> bool:
        return self._running and self._cap.isOpened()

    def read(self, timeout: float = 0.05) -> Tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            if self._frame_seq == self._last_returned_seq and self._running:
                self._cond.wait(timeout=timeout)
            if self._frame is None:
                return False, None
            self._last_returned_seq = self._frame_seq
            return True, self._frame.copy()

    def release(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._cap.release()


def _is_builtin_camera_name(name: str, unique_id: str = "") -> bool:
    low_name = name.lower()
    low_uid = unique_id.lower()
    if "iphone" in low_name or "ipad" in low_name or "continuity" in low_name:
        return False
    return (
        "facetime" in low_name
        or "built-in" in low_name
        or "wbudowana" in low_name
        or "macbook" in low_name
        or "builtin" in low_uid
    )


def _list_cameras_macos_avfoundation() -> Optional[List[CameraDeviceInfo]]:
    """Pobiera listę kamer z AVFoundation w identycznej kolejności (sort po uniqueID) jak OpenCV.

    Nie otwiera strumienia wideo, dzięki czemu nie wybudza aparatu iPhone'a (Continuity Camera) w kieszeni.
    """
    if sys.platform != "darwin":
        return None

    try:
        import ctypes

        avf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")

        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        msg_id_arg = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_uint = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_at_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(
            ("objc_msgSend", objc)
        )
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )

        av_cls = objc.objc_getClass(b"AVCaptureDevice")
        if not av_cls:
            return None

        sel_devs = objc.sel_registerName(b"devicesWithMediaType:")
        sel_count = objc.sel_registerName(b"count")
        sel_obj_at = objc.sel_registerName(b"objectAtIndex:")
        sel_uid = objc.sel_registerName(b"uniqueID")
        sel_name = objc.sel_registerName(b"localizedName")
        sel_utf8 = objc.sel_registerName(b"UTF8String")

        raw_devices: List[Tuple[str, str]] = []
        seen_uids = set()

        for sym_name in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):
            try:
                media_type_ptr = ctypes.c_void_p.in_dll(avf, sym_name).value
            except ValueError:
                continue
            if not media_type_ptr:
                continue

            arr = msg_id_arg(av_cls, sel_devs, media_type_ptr)
            if not arr:
                continue

            count = int(msg_uint(arr, sel_count))
            for i in range(count):
                dev = msg_at_idx(arr, sel_obj_at, i)
                if not dev:
                    continue
                uid_ns = msg_id(dev, sel_uid)
                name_ns = msg_id(dev, sel_name)
                uid_bytes = msg_cstr(uid_ns, sel_utf8) if uid_ns else None
                name_bytes = msg_cstr(name_ns, sel_utf8) if name_ns else None
                uid = uid_bytes.decode("utf-8", errors="replace") if uid_bytes else f"dev_{i}"
                name = name_bytes.decode("utf-8", errors="replace") if name_bytes else f"Kamera {i}"
                if uid not in seen_uids:
                    seen_uids.add(uid)
                    raw_devices.append((uid, name))

        # OpenCV w cap_avfoundation_mac.mm sortuje urządzenia leksykograficznie po uniqueID
        raw_devices.sort(key=lambda item: item[0])
        return [
            CameraDeviceInfo(
                index=idx,
                name=name,
                unique_id=uid,
                is_builtin=_is_builtin_camera_name(name, uid),
            )
            for idx, (uid, name) in enumerate(raw_devices)
        ]
    except Exception:
        return None


def list_available_cameras(max_probe: int = 4) -> List[CameraDeviceInfo]:
    """Zwraca listę wykrytych kamer w systemie wraz z ich indeksami OpenCV."""
    mac_cams = _list_cameras_macos_avfoundation()
    if mac_cams is not None and len(mac_cams) > 0:
        return mac_cams

    # Linux: odczyt nazw z /sys/class/video4linux bez kosztownego otwierania każdego urządzenia
    if sys.platform.startswith("linux"):
        v4l_root = Path("/sys/class/video4linux")
        if v4l_root.is_dir():
            linux_cams: List[CameraDeviceInfo] = []
            for entry in sorted(v4l_root.glob("video*")):
                suffix = entry.name.replace("video", "")
                if not suffix.isdigit():
                    continue
                idx = int(suffix)
                name_file = entry / "name"
                cam_name = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.is_file() else f"Kamera {idx}"
                linux_cams.append(CameraDeviceInfo(index=idx, name=cam_name, is_builtin=(idx == 0)))
            if linux_cams:
                return linux_cams

    # Fallback: szybkie sprawdzenie indeksów OpenCV
    probed: List[CameraDeviceInfo] = []
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            probed.append(CameraDeviceInfo(index=idx, name=f"Kamera #{idx}", is_builtin=(idx == 0)))
            cap.release()
    if not probed:
        probed.append(CameraDeviceInfo(index=0, name="Kamera domyślna #0", is_builtin=True))
    return probed


def default_camera_list_position(cameras: Sequence[CameraDeviceInfo]) -> int:
    """Wybiera domyślną pozycję kursora (preferuje wbudowaną kamerę MacBooka zamiast iPhone'a)."""
    for pos, cam in enumerate(cameras):
        if cam.is_builtin:
            return pos
    return 0


def parse_selector_key_bytes(seq: bytes) -> Optional[str]:
    """Tłumaczy sekwencję bajtów terminala na akcję menu wyboru kamery."""
    if seq in (b"\t", b"\x1b[B", b"\x1bOB"):  # Tab lub Strzałka w dół
        return "next"
    if seq in (b"\x1b[Z", b"\x1b[A", b"\x1bOA"):  # Shift+Tab lub Strzałka w górę
        return "prev"
    if seq in (b"\r", b"\n"):  # Enter
        return "confirm"
    if seq in (b"q", b"Q", b"\x03", b"\x1b"):  # 'q', Ctrl+C lub samotny ESC
        return "quit"
    return None


def _select_camera_tty(cameras: Sequence[CameraDeviceInfo], initial_pos: int) -> int:
    """Interaktywne menu w terminalu (Tab / Strzałki Góra-Dół + Enter)."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    pos = initial_pos % len(cameras)
    n_items = len(cameras)

    print("\n=== Wybierz źródło obrazu (kamera) ===")
    print(" [Tab] / [Strzałki Góra/Dół] - zmiana  |  [Enter] - zatwierdź  |  [q] - wyjdź\n")

    def _render_menu(first_draw: bool = False) -> None:
        if not first_draw:
            sys.stdout.write(f"\x1b[{n_items}A")
        for i, cam in enumerate(cameras):
            marker = " >" if i == pos else "  "
            badge = " (wbudowana)" if cam.is_builtin else ""
            line = f"{marker} [{cam.index}] {cam.name}{badge}"
            if i == pos:
                sys.stdout.write(f"\r\x1b[2K\x1b[1;36m{line}\x1b[0m\n")
            else:
                sys.stdout.write(f"\r\x1b[2K{line}\n")
        sys.stdout.flush()

    _render_menu(first_draw=True)

    try:
        tty.setcbreak(fd)
        while True:
            b = os.read(fd, 1)
            if not b:
                break
            if b == b"\x1b":
                # Sprawdź czy to sekwencja klawisza specjalnego (np. strzałka \x1b[A lub Shift+Tab \x1b[Z)
                while select.select([fd], [], [], 0.025)[0]:
                    b += os.read(fd, 1)
                    if len(b) >= 3:
                        break

            action = parse_selector_key_bytes(b)
            if action == "next":
                pos = (pos + 1) % n_items
                _render_menu()
            elif action == "prev":
                pos = (pos - 1) % n_items
                _render_menu()
            elif action == "confirm":
                break
            elif action == "quit":
                print("\n[!] Anulowano wybór kamery.")
                raise SystemExit(0)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    chosen = cameras[pos]
    print(f"\n[+] Wybrano kamerę [{chosen.index}]: {chosen.name}")
    return chosen.index


def _select_camera_opencv_window(cameras: Sequence[CameraDeviceInfo], initial_pos: int) -> int:
    """Awaryjne graficzne menu wyboru kamery w oknie OpenCV (gdy brak interaktywnego terminala TTY)."""
    win_name = "Wybierz zrodlo kamery"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    w, h = 760, max(280, 140 + 46 * len(cameras))
    cv2.resizeWindow(win_name, w, h)
    pos = initial_pos % len(cameras)
    n_items = len(cameras)

    try:
        while True:
            img = np.full((h, w, 3), (32, 35, 42), dtype=np.uint8)
            cv2.putText(img, "WYBIERZ ZRODLO OBRAZU (KAMERE)", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 240, 255), 2, cv2.LINE_AA)
            cv2.putText(img, "[Tab / Strzalki Gora-Dol] Przelacz   |   [Enter] Zatwierdz   |   [q/ESC] Wyjdz", (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 195, 205), 1, cv2.LINE_AA)

            for i, cam in enumerate(cameras):
                y = 125 + i * 44
                is_sel = i == pos
                if is_sel:
                    cv2.rectangle(img, (24, y - 28), (w - 24, y + 10), (65, 80, 95), -1)
                    cv2.rectangle(img, (24, y - 28), (w - 24, y + 10), (0, 240, 255), 1)
                prefix = "> " if is_sel else "  "
                badge = " (wbudowana)" if cam.is_builtin else ""
                label = f"{prefix}[{cam.index}] {cam.name}{badge}"
                # Zamiana znaków spoza ASCII dla czcionki OpenCV
                ascii_label = label.encode("ascii", errors="ignore").decode("ascii")
                col = (100, 255, 140) if is_sel else (220, 220, 220)
                cv2.putText(img, ascii_label, (36, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2 if is_sel else 1, cv2.LINE_AA)

            cv2.imshow(win_name, img)
            key = cv2.waitKeyEx(16)
            if key < 0:
                continue
            low16 = key & 0xFFFF
            if key in (9, 63233, 65364, 2621440, 1) or (key > 255 and low16 in (0xF701, 0xFF54)):
                pos = (pos + 1) % n_items
            elif key in (63232, 65362, 2490368, 0) or (key > 255 and low16 in (0xF700, 0xFF52)):
                pos = (pos - 1) % n_items
            elif low16 in (13, 10):
                return cameras[pos].index
            elif low16 in (ord("q"), 27):
                raise SystemExit(0)
    finally:
        cv2.destroyWindow(win_name)


def select_camera_source() -> int:
    """Wyświetla listę dostępnych kamer przed uruchomieniem okna 3D i zwraca wybrany indeks."""
    cameras = list_available_cameras()
    initial_pos = default_camera_list_position(cameras)
    if sys.stdin.isatty():
        try:
            return _select_camera_tty(cameras, initial_pos)
        except Exception:
            pass
    return _select_camera_opencv_window(cameras, initial_pos)


def init_camera(
    indices: Sequence[int] = (0, 1),
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    camera_index: Optional[int] = None,
) -> ThreadedCamera:
    """Inicjalizuje wskazaną (lub pierwszą dostępną) kamerę z odczytem w osobnym wątku."""
    target_indices: Sequence[int] = (camera_index,) if camera_index is not None else indices

    for cam_idx in target_indices:
        if sys.platform == "darwin":
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap = cv2.VideoCapture(cam_idx)
        else:
            cap = cv2.VideoCapture(cam_idx)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 60)

            # Krótka rozgrzewka matrycy (pierwsze klatki AVFoundation potrafią być czarne)
            ret = False
            frame = None
            deadline = time.perf_counter() + 0.6
            while time.perf_counter() < deadline:
                ret, frame = cap.read()
                if ret and frame is not None and int(frame.max()) > 0:
                    break
                time.sleep(0.02)

            if ret:
                if frame is not None and int(frame.max()) == 0:
                    print(
                        f"[!] Uwaga: kamera o indeksie {cam_idx} zwraca czarny obraz "
                        "(upewnij się, że nie wybrano zablokowanego iPhone'a lub zasłoniętego obiektywu)."
                    )
                print(f"[+] Kamera zainicjalizowana pomyślnie (indeks {cam_idx}, wątek bezlagowy)")
                return ThreadedCamera(cap)
            cap.release()

    raise RuntimeError(
        "Nie udało się otworzyć wybranej kamery! Sprawdź uprawnienia do kamery w Ustawieniach systemowych macOS."
    )
