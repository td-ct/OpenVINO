# Herkunft der Assets

## Standardbild

- Datei: `standard-image.jpg`
- Original: [Intel OpenVINO Notebooks Storage, `coco.jpg`](https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/image/coco.jpg)
- Verwendung im Originalkontext: [OpenVINO Hello World](https://github.com/openvinotoolkit/openvino_notebooks/tree/latest/notebooks/hello-world)
- SHA-256 der Originaldatei: `7323b3ed7510c5b96476d3d5e9828d2a7da177b122927ab9cbb4c211c111e895`
- SHA-256 der mitgelieferten Datei: `bbc409f664abfc67511e0182c86ea1279d3cefa3a6cc63ee4ffe1b10995bd8a2`

Für die mitgelieferte Kopie wurden JPEG-APP1-/EXIF- und Kommentarsegmente entfernt. Die Bilddaten ab dem Start-of-Scan wurden unverändert übernommen; das Bild wurde danach erneut visuell geprüft. Das Motiv zeigt einen Hund und weitere Straßenobjekte.

Das OpenVINO-Notebooks-Repository führt die [Apache License 2.0](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/LICENSE). Rechte der ursprünglichen Fotografie bleiben davon unberührt. Vor einer produktiven Weiterverbreitung sollten die Rechte an der Originalfotografie gesondert geprüft werden.

## ImageNet-Labels

- Datei: `imagenet-synset.txt`
- Original: [ONNX Models, `synset.txt`](https://github.com/onnx/models/blob/main/validated/vision/classification/synset.txt)
- SHA-256: `acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355`
- 1000 Zeilen; die App verwendet den Text nach der Synset-ID und vor dem ersten Komma als Anzeigename

## Modelle

Die ONNX-Modelle werden nicht ins Repository gelegt, sondern bei Bedarf aus den in `config/models.json` gepinnten URLs geladen. Ihre Bytegrößen und SHA-256-Werte wurden gegen die tatsächlich heruntergeladenen Dateien geprüft. Das ONNX-Models-Repository steht unter Apache 2.0; die jeweilige Modelldokumentation und die ursprünglichen Trainings-/Modellrechte bleiben maßgeblich.

Eine Kopie des Apache-2.0-Textes liegt unter `LICENSE-Apache-2.0.txt`.
