# Experimental handwriting with MC2 and Mask R-CNN

Install `occular-ocr` and run `ocr page.png --handwritten --cpu --json`.
The loader downloads the [ONNX assets](https://huggingface.co/Shivin11/occular-ocr/tree/770fc337021e91d1a34bf9b6987c1710a64488b9/handwritten/mc2-r864-e40-onnx-v1) on demand.
For pre-cropped lines use `read_handwritten_line` or `read_handwritten_lines`. They skip the page detector.
The handwriting pipeline processes the entire page, including PDF pages with text layers.
Review the result for missing or repeated lines and errors on mixed pages.

For offline use, warm the cache with a handwriting page before setting `HF_HUB_OFFLINE=1`.
Alternatively, set `OCCULAR_HANDWRITTEN_DIR` to a trusted directory containing the seven model and
configuration files listed below. The remote manifest is included here for provenance.
Check the [weight license](../WEIGHTS_LICENSE.md) separately from the code license.

|File|Bytes|SHA256|
|---|---:|---|
|alphabet.json|1088|907bdf4f49443da6daac2e4e3dc343a0590c61f6c668d87308c62acc4f9ae8fc|
|config.json|1583|3949a77955e03f660fc6c970ad4a1cdce3c3787451e33d11ba24e706984f97c7|
|detector.onnx|183735206|8758ef07a3e73c8589da875685d3a11ea5c6ef447f4d6855dbfcae781f28020b|
|encoder.onnx|420949244|fca9e3616df5cb5eefef91df22b4096130c4e6f7ea9e92cc52b9a1d6430e2eef|
|generation_config.json|210|fdd5a8f44cb24005b7e384a6c3cc7d559f566e59dc13f54d1071178e43b33253|
|preprocessor_config.json|351|7d50a40f5f8acd07f83d5939dd101eb2125ca2fc5891c633c6c8315667bc31ae|
|step.onnx|711028844|dcd098acfa1b42a37214fcaaa059a109ca7f2e960e6bd4503ec9922a4a31c65b|
|manifest.json|3066|8853d3e072f9c41121c8504a08f2c31e9af8859baf868aa281b99e9a142ba2f0|
