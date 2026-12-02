# Katalog scen CAD (`scenes/`)

Wrzuć tutaj pliki **`.stl`** (binarne lub ASCII) albo **`.obj`** (opcjonalnie z plikiem kolorów **`.mtl`**) wyeksportowane z dowolnego programu CAD (Fusion 360, SolidWorks, FreeCAD, Inventor, Onshape, Blender).

## Zasady działania (KISS)
1. **Automatyczne wykrywanie:** Wszystkie pliki `.stl` i `.obj` z tego katalogu są ładowane przy starcie `python apps/run_virtual_window.py`.
2. **Skala fizyczna 1:1:** `1 jednostka w pliku = 1 mm` w Wirtualnym Oknie (spójnie z siatką stołu o oczku `50 × 50 mm`). Eksportując z programu CAD, upewnij się, że jednostką eksportu są **milimetry (mm)**.
3. **Automatyczne ułożenie na stole:** Model jest centrowany w osi `X = 0`, opierany podstawą o blat stołu (`Y = -89.5 mm`) i umieszczany za szybą ekranu (`Z < 0`).

## Sterowanie w oknie 3D
* **Strzałki `↑` / `↓`** – przesuwanie obiektu w przód (w głąb stołu `-Z`) / w tył (do szyby `+Z`).
* **Strzałki `←` / `→`** – przesuwanie obiektu w lewo (`-X`) / w prawo (`+X`).
* **`Spacja` / `Shift`** – przesuwanie obiektu w górę (`+Y`) / w dół (`-Y`).
* **`0`** – reset pozycji obiektu do domyślnego środka na blacie stołu.
* **`n` / `p`** – przełączanie na następną / poprzednią scenę (scena kostek Rubika + wszystkie modele z `scenes/`).
* **`u`** – przełączenie osi pionowej **`Y-up` ↔ `Z-up`** (przydatne, gdy CAD wyeksportował bryłę „leżącą na boku” bez zmiany skali 1:1).
* **`r`** – obrót modelu o `90°` wokół osi pionowej na blacie stołu.
* **`b`** – włączenie/wyłączenie rysowania dwustronnego ścianek (przydatne dla otwartych powierzchni o zerowej grubości).
