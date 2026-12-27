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
cmake --build build --config Debug --parallel
```

Die Anwendungsdateien liegen anschließend unter `build/Release/OpenVINOWorkbench.exe` und `build/Debug/OpenVINOWorkbench.exe`. CMake kopiert `config` und `assets` in beide Ausgabeverzeichnisse.

## Release und Debug

Das gepinnte OpenVINO-2026.3.1-Archiv verwendet diese Namen:

| Komponente | Release | Debug |
|---|---|---|
| Runtime-DLL | `openvino.dll` | `openvinod.dll` |
| Importbibliothek | `openvino.lib` | `openvinod.lib` |
| DLL-Verzeichnis | `runtime/bin/intel64/Release` | `runtime/bin/intel64/Debug` |
| Importbibliotheken | `runtime/lib/intel64/Release` | `runtime/lib/intel64/Debug` |

Viele Plugin- und Frontend-DLLs tragen in Debug ebenfalls ein abschließendes `d`, beispielsweise `openvino_onnx_frontendd.dll`. Das gilt jedoch nicht ausnahmslos für jede Datei; einzelne NPU-Komponenten behalten in beiden Konfigurationen denselben Namen.

CMake setzt den Delay Load deshalb konfigurationsabhängig auf `/DELAYLOAD:openvino.dll` beziehungsweise `/DELAYLOAD:openvinod.dll`. Der Runtime-Loader sucht mit `_DEBUG` entsprechend nach `openvinod.dll`, anderenfalls nach `openvino.dll`.

Für Visual Studio ist eine konfigurationsabhängige Debugging-Umgebung vorzuziehen. Unter **Projekt → Eigenschaften → Debugging → Environment** gelten beispielsweise mit `<OV>` als OpenVINO-Root und `<TBB>` als vorhandenem TBB-Verzeichnis:

```text
Release:
PATH=<OV>\runtime\bin\intel64\Release;<TBB>;%PATH%
OPENVINO_LIB_PATHS=<OV>\runtime\bin\intel64\Release;<TBB>

Debug:
PATH=<OV>\runtime\bin\intel64\Debug;<TBB>;%PATH%
OPENVINO_LIB_PATHS=<OV>\runtime\bin\intel64\Debug;<TBB>
```

Dadurch steht bei jedem Start aus Visual Studio das passende Verzeichnis vor einem gegebenenfalls machinesweit eingetragenen anderen OpenVINO-Verzeichnis. Die Umgebung gilt nur für Starts aus Visual Studio, nicht für einen späteren Doppelklick auf die EXE.

Der bestätigte TBB-Ordner `runtime/3rdparty/tbb/bin` kann dagegen für beide Konfigurationen gemeinsam verwendet werden: Dort liegen beispielsweise `tbb12.dll` und `tbb12_debug.dll` beziehungsweise `tbbmalloc.dll` und `tbbmalloc_debug.dll` mit unterschiedlichen Dateinamen nebeneinander.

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
