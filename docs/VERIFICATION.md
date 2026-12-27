# Verifikation

## Ausgeführte Prüfungen

### Portable Kern-Tests

```text
cmake -S . -B build -DOVWB_WITH_OPENVINO=OFF -DOVWB_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Ergebnis: **13/13 Tests bestanden** in Debug, Release sowie einem weiteren Lauf mit `-Werror`, AddressSanitizer und UndefinedBehaviorSanitizer. Abgedeckt sind JSON, SHA-256, URL-Allowlist, Manifeste, Gerätematrizen, Bildvorverarbeitung, Softmax/Top-5, Latenzstatistiken, sequenzielle und parallele Läufe, Fehlerfälle, Hintergrundvalidierung, Ergebnisdateien und Downloadvalidierung.

### OpenVINO-Header und Archiv

- Windows-Archiv 2026.3.1 heruntergeladen und gegen den Intel-SHA-256-Wert verifiziert
- Linux-Archiv 2026.3.1 heruntergeladen und gegen den Intel-SHA-256-Wert verifiziert
- `openvino_engine.cpp` mit GNU C++ im Syntax-only-Modus gegen die echten Windows-2026.3.1-Header geprüft
- dabei den NPU-Property-Include und die `ov::Version`-Serialisierung an die tatsächliche API angepasst
- Dateiliste und importierte CMake-Ziele des Windows-Archivs geprüft: Release verwendet `openvino.dll`/`openvino.lib`, Debug `openvinod.dll`/`openvinod.lib`; Delay Load und Runtime-Loader wurden entsprechend konfigurationsabhängig gemacht
- Runtime-Loader mit Windows-API-Stub in beiden Konfigurationen ausgeführt: Release wählte nachweislich `openvino.dll`, Debug `openvinod.dll`
- TBB-Archivpfad `runtime/3rdparty/tbb/bin` geprüft: Release und Debug liegen dort mit unterschiedlichen Dateinamen wie `tbb12.dll`/`tbb12_debug.dll` nebeneinander

### Echter CPU-Smoke-Test

Mit der offiziellen Linux-Runtime 2026.3.1 und den drei verifizierten ONNX-Dateien wurden Kompilierung, Warmup, zwei Inferenzen und Top-5 für jedes Modell ausgeführt:

- SqueezeNet 1.1: erfolgreich
- MobileNetV2: erfolgreich nach statischem Reshape
- ResNet-101: erfolgreich nach statischem Reshape

Der Test verwendete ein synthetisches RGB-Bild. Seine Klassenvorhersagen und FPS sind daher keine Aussage über Bildgenauigkeit oder Notebook-Leistung.

Der Smoke-Test hat zunächst gezeigt, dass MobileNetV2 und ResNet-101 dynamische Eingabeformen besitzen. Der Adapter reshapet jetzt vor `compile_model` auf `1×3×224×224`.

### Assets

- Alle drei ONNX-Downloads und die Labeldatei wurden per SHA-256 verifiziert
- Das Standardbild wurde nach dem Entfernen von EXIF-/Kommentarsegmenten erneut visuell auf Intaktheit geprüft

## Noch auf dem Zielnotebook zu prüfen

- MSVC-Build und Linken der Windows-Executable
- Start der Win32-Konsole und interaktiven Menüführung
- WIC-Dekodierung und Dateidialog für eigene Bilder
- WinHTTP-Downloads hinter den jeweiligen Proxy-/TLS-Einstellungen
- Authenticode-/Herausgeberprüfung und UAC-Installer
- WinGet-Installation und Registry-Erkennung
- CPU-, GPU- und NPU-Kompilierung aller drei Modelle mit den installierten Treibern
- NPU-HETERO; Intel dokumentiert diese Kombination als modellabhängig beziehungsweise nur teilweise unterstützt
- Eigener paralleler Scheduler auf echter CPU+GPU+NPU-Hardware
- Hintergrundmodus und tatsächlicher Energieverbrauch
- EXIF-Ausrichtung eigener Fotos; der aktuelle WIC-Pfad normalisiert die Ausrichtung nicht ausdrücklich

Die aktuellen Ergebnisse sind deshalb ein verifizierter Kern und CPU-Nachweis, noch kein abgeschlossener Windows-/NPU-Abnahmetest.
