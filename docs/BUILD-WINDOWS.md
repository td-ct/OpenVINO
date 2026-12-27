# Windows-Build

## Voraussetzungen

- Windows 11 x64
- Visual Studio 2022 mit „Desktopentwicklung mit C++“, Windows-SDK und der in Visual Studio enthaltenen CMake-Unterstützung
- Aktueller Intel-NPU-Treiber für die NPU und ein passender Intel-Grafiktreiber für die GPU
- Das gepinnte OpenVINO-2026.3.1-Archiv aus `config/dependencies.json`

Für den Build wird das OpenVINO-SDK benötigt. Die später gebaute App kann dasselbe Archiv über ihren Enabler für Endbenutzer nachladen. Python wird weder für den Build noch für die Ausführung benötigt; die Modelle liegen bereits als statische ONNX-Dateien vor.

## OpenVINO für den Build bereitstellen

Lade das unter `openvino-runtime-archive` eingetragene Intel-Archiv herunter und prüfe es mit dem im Manifest stehenden SHA-256-Wert:

```bat
certutil -hashfile openvino_toolkit_windows_2026.3.1.22476.56d9685302d_x86_64.zip SHA256
tar -xf openvino_toolkit_windows_2026.3.1.22476.56d9685302d_x86_64.zip
```

Der entpackte Root-Ordner enthält ein `runtime`-Verzeichnis. Die CMake-Paketdatei liegt unter `runtime/cmake`.

## Anwendung bauen

Pfad und Generator an die eigene Installation anpassen:

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DOpenVINO_DIR=C:\openvino\runtime\cmake -DOVWB_WITH_OPENVINO=ON
cmake --build build --config Release --parallel
```

Die Executable liegt anschließend typischerweise unter `build/Release/OpenVINOWorkbench.exe`. CMake kopiert `config` und `assets` neben die Executable. MSVC verwendet `/DELAYLOAD:openvino.dll`, damit die App ihr Runtime-Verzeichnis vor dem ersten OpenVINO-Aufruf registrieren kann.

## Nur Kern und Tests bauen

Auf Windows oder Linux:

```bat
cmake -S . -B build -DOVWB_WITH_OPENVINO=OFF -DOVWB_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Erststart und eigene Verzeichnisse

Die Resource-Dateien werden standardmäßig neben der Executable gesucht. Benutzerdaten liegen standardmäßig unter `%LOCALAPPDATA%\OpenVINOWorkbench`.

```bat
OpenVINOWorkbench.exe --resource-root "C:\work\OpenVINO\build\Release" --data-root "D:\AI\OpenVINOWorkbench" --check
```

Die WinGet-Alternative `openvino-runtime-winget` installiert OpenVINO 2026.3.0 und ist nicht bitidentisch mit dem empfohlenen 2026.3.1-Archiv. Die App ermittelt deren Appx-Installationsort über Microsoft PowerShell und prüft die geladene Version. Für reproduzierbare Ergebnisse ist das Archiv die Standardwahl. Nach einem Runtime-Wechsel die App neu starten.
